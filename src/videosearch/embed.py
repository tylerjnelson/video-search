"""Clip embeddings with Qwen3-VL-Embedding-2B.

Each clip is embedded from its frames plus its text in one pass, giving one
L2-normalised 2048-d vector. Frames come from ffmpeg at 2 fps (at most 32, long side
at most 768 px). The text (`clip_text`) is the visual caption, the audio notes, the
speech with its language (plus an English translation of non-English speech) and the
on-screen text. The file name is not embedded: it is
searched through the keyword index.

Vectors are also written to a sidecar (`embed.npy`, float16, one row per clip
index, plus `embed.json`), so the database can be rebuilt without the GPU.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from pathlib import Path

import numpy as np

from . import db, frames

log = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-VL-Embedding-2B"
DIMS = 2048
FPS = 2.0                 # target sampling rate
MAX_FRAMES = 32
MIN_FRAMES_SHORT = 4      # very short clips sample faster to get at least this many
FRAME_MAX_SIDE = 768
MAX_LENGTH = 8192         # model input cap, in tokens
TEXT_MAX_TOKENS = 1500    # 32 frames take ~5.8k tokens; this leaves room for the rest
DOC_INSTRUCTION = "Represent the user's input."
QUERY_INSTRUCTION = "Retrieve videos relevant to the query."
TEXT_FORMAT = "composed-wtrh:v1"  # bump when the layout of `clip_text` changes


def settings() -> dict:
    """Everything that changes the vectors; hashed into the stage version."""
    return {
        "model": MODEL, "fps": FPS, "max_frames": MAX_FRAMES, "min_frames_short": MIN_FRAMES_SHORT,
        "frame_max_side": FRAME_MAX_SIDE, "max_length": MAX_LENGTH,
        "text_max_tokens": TEXT_MAX_TOKENS, "doc_instruction": DOC_INSTRUCTION,
        "text_format": TEXT_FORMAT,
    }


def settings_hash() -> str:
    return hashlib.sha256(json.dumps(settings(), sort_keys=True).encode()).hexdigest()[:8]


# --------------------------------------------------------------------------- inputs

def frame_count(duration: float, src_fps: float | None) -> int:
    """Frames to take from a clip: 2 per second, 4..32, no more than the source has, even."""
    n = min(max(int(duration * FPS), MIN_FRAMES_SHORT), MAX_FRAMES)
    if src_fps:
        n = min(n, int(duration * src_fps))
    return max(n - n % 2, 2)  # the model merges frame pairs


def clip_text(caption: str | None, notes: str | None, transcript: str | None,
              language: str | None, ocr_text: str | None, translation: str | None = None,
              heard: str | None = None) -> str:
    """The text part of a clip's embedding input, one line per part, empty parts left out:

        Description: <visual caption>
        Audio: <audio notes>
        Speech (<Language>): <transcript>      (`Speech: ...` when the language is unknown)
        Speech (also heard): <words>          (what the second speech model heard that the first did not)
        Speech (English translation): <translation>   (non-English speech only)
        On-screen text: <on-screen text>
    """
    parts = []
    if caption and caption.strip():
        parts.append(f"Description: {caption.strip()}")
    if notes and notes.strip():
        parts.append(f"Audio: {notes.strip()}")
    if transcript and transcript.strip():
        label = f"Speech ({language})" if language else "Speech"
        parts.append(f"{label}: {transcript.strip()}")
    if heard and heard.strip():
        parts.append(f"Speech (also heard): {heard.strip()}")
    if transcript and transcript.strip():
        if translation and translation.strip():
            parts.append(f"Speech (English translation): {translation.strip()}")
    if ocr_text and ocr_text.strip():
        parts.append(f"On-screen text: {ocr_text.strip()}")
    return "\n".join(parts)


# --------------------------------------------------------------------------- model

class Embedder:
    """Qwen3-VL-Embedding-2B (SDPA attention; bf16 on GPU, fp32 on CPU). One input at a time."""

    def __init__(self, device: str = "cuda"):
        import torch
        import transformers
        from transformers import AutoProcessor
        from transformers.models.qwen3_vl.modeling_qwen3_vl import (
            Qwen3VLModel, Qwen3VLPreTrainedModel)

        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()

        class _Net(Qwen3VLPreTrainedModel):  # checkpoint keys start with `model.`
            _checkpoint_conversion_mapping = {}
            accepts_loss_kwargs = False

            def __init__(self, config):
                super().__init__(config)
                self.model = Qwen3VLModel(config)
                self.post_init()

            def forward(self, **kw):
                return self.model(**kw).last_hidden_state

        self.torch = torch
        self.device = device
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.net = _Net.from_pretrained(
            MODEL, dtype=dtype, attn_implementation="sdpa").to(device).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL, padding_side="right")
        self.revision = getattr(self.net.config, "_commit_hash", None)

    def move(self, device: str) -> None:
        """Move the weights (dtype kept): to "cpu" to park them in system memory, back to the
        GPU in a second or two instead of reading the checkpoint from disk again."""
        self.net.to(device)
        self.device = device

    def truncate_text(self, text: str, max_tokens: int) -> str:
        tok = self.processor.tokenizer
        ids = tok(text, add_special_tokens=False)["input_ids"]
        return text if len(ids) <= max_tokens else tok.decode(ids[:max_tokens])

    def _encode(self, content: list[dict], instruction: str) -> tuple[np.ndarray, int]:
        from qwen_vl_utils.vision_process import process_vision_info

        msgs = [{"role": "system", "content": [{"type": "text", "text": instruction}]},
                {"role": "user", "content": content}]
        text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        _, videos, kwargs = process_vision_info(
            [msgs], image_patch_size=16, return_video_metadata=True, return_video_kwargs=True)
        vids = meta = None
        if videos:
            vids, meta = map(list, zip(*videos))
        inputs = self.processor(
            text=text, videos=vids, video_metadata=meta, truncation=True, max_length=MAX_LENGTH,
            padding=True, do_resize=False, return_tensors="pt", **kwargs).to(self.device)
        with self.torch.inference_mode():
            hidden = self.net(**inputs)
        mask = inputs["attention_mask"]
        last = int(mask.shape[1] - 1 - mask.flip(dims=[1]).argmax(dim=1)[0])
        vec = self.torch.nn.functional.normalize(hidden[0, last].float(), dim=-1)
        return vec.cpu().numpy(), int(mask.sum())

    def embed_clip(self, images: list[np.ndarray], fps: float, text: str) -> tuple[np.ndarray, bool]:
        """Embed BGR frames sampled at `fps` plus text; returns (vector, text was shortened)."""
        from PIL import Image

        video = [Image.fromarray(img[:, :, ::-1]) for img in images]
        total_pixels = 10 * 768 * 32 * 32  # per-clip pixel budget (found in the feasibility tests)
        shortened = False
        for budget in (TEXT_MAX_TOKENS, 300, 0):  # retry with less text if over the cap
            body = self.truncate_text(text, budget) if budget else ""
            shortened = shortened or body != text
            content = [{"type": "video", "video": video, "sample_fps": fps,
                        "total_pixels": total_pixels}]
            if body:
                content.append({"type": "text", "text": body})
            vec, n_tokens = self._encode(content, DOC_INSTRUCTION)
            if n_tokens < MAX_LENGTH:
                return vec, shortened
        raise RuntimeError("clip does not fit the model's input length")

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([{"type": "text", "text": text}], QUERY_INSTRUCTION)[0]


def load_model(device: str = "cuda") -> Embedder:
    return Embedder(device)


# --------------------------------------------------------------------------- per clip

def embed_clip(embedder, path: Path, start: float, end: float, src_fps: float | None,
               text: str) -> tuple[np.ndarray, int, bool]:
    """Vector, number of frames used and whether the text was shortened."""
    n = frame_count(end - start, src_fps)
    images = frames.clip_frames(path, start, end, n, FRAME_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    vec, shortened = embedder.embed_clip(images, len(images) / (end - start), text)
    return unit(vec), len(images), shortened


def unit(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-12)


# --------------------------------------------------------------------------- storage

def store_vectors(con: sqlite3.Connection, clip_ids: list[int], vectors: np.ndarray) -> None:
    """Replace the `clip_vec` rows of these clips."""
    for cid, vec in zip(clip_ids, vectors):
        con.execute("DELETE FROM clip_vec WHERE clip_id=?", (cid,))
        con.execute("INSERT INTO clip_vec(clip_id, embedding) VALUES (?, ?)",
                    (cid, np.asarray(vec, dtype=np.float32).tobytes()))


def save_meta(con: sqlite3.Connection, revision: str | None) -> None:
    db.set_meta(con, "embed_model", MODEL)
    db.set_meta(con, "embed_revision", revision or "")
    db.set_meta(con, "embed_dims", str(DIMS))
    db.set_meta(con, "embed_query_instruction", QUERY_INSTRUCTION)
    db.set_meta(con, "embed_doc_instruction", DOC_INSTRUCTION)
    db.set_meta(con, "embed_settings", json.dumps(settings(), sort_keys=True))


def rebuild_vectors(con: sqlite3.Connection, sidecars: Path) -> int:
    """Refill `clip_vec` from the `embed.npy` sidecars (no GPU). Returns clips restored.

    Sidecars whose clip count no longer matches the database are skipped.
    """
    restored = 0
    videos = con.execute("SELECT id, sha256 FROM videos WHERE status='done' "
                         "AND duplicate_of IS NULL").fetchall()
    for v in videos:
        npy = sidecars / v["sha256"] / "embed.npy"
        if not npy.exists():
            continue
        clips = con.execute("SELECT id FROM clips WHERE video_id=? ORDER BY idx", (v["id"],))
        ids = [r[0] for r in clips]
        arr = np.load(npy)
        if arr.shape != (len(ids), DIMS):
            log.warning("embed sidecar of video %d does not match its clips; skipped", v["id"])
            continue
        store_vectors(con, ids, arr.astype(np.float32))
        restored += len(ids)
    return restored
