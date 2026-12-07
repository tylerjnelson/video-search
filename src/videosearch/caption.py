"""Short visual caption per clip with Qwen3-VL-2B-Instruct.

The caption describes what is seen (people, objects, setting, actions, type of
footage). It feeds keyword search, the optional text-only reranker and the
results page, but is not part of the embedding input, so captions can be
skipped at ingest and back-filled later without re-embedding.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from . import frames

log = logging.getLogger(__name__)

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
FRAMES = 8              # evenly spaced frames per clip
FRAME_MAX_SIDE = 768
MAX_NEW_TOKENS = 120    # greedy decoding
PROMPT = (
    "Describe what is visually shown in this video for a search index, in 2-3 sentences. "
    "Mention the people or characters, objects, setting, actions and the type of footage "
    "(e.g. video game, screen recording, selfie video). Do not transcribe any on-screen text."
)


class Captioner:
    def __init__(self, device: str = "cuda"):
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        transformers.logging.set_verbosity_error()
        transformers.logging.disable_progress_bar()  # "Loading weights" bar on the console
        self.torch = torch
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(MODEL)
        self.device = device

    def caption(self, images: list[np.ndarray], fps: float, prompt: str | None = None,
                max_new_tokens: int | None = None) -> str:
        """Caption a clip from its BGR frames, sampled at `fps` frames per second.

        `prompt` and `max_new_tokens` replace the defaults (the experiments use them)."""
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        video = [Image.fromarray(img[:, :, ::-1]) for img in images]
        msgs = [{"role": "user", "content": [
            {"type": "video", "video": video, "sample_fps": fps},
            {"type": "text", "text": prompt or PROMPT},
        ]}]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        _, videos, video_kwargs = process_vision_info(
            msgs, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True)
        videos, metadata = map(list, zip(*videos))
        inputs = self.processor(text=[text], videos=videos, video_metadata=metadata,
                                do_resize=False, return_tensors="pt", **video_kwargs).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens or MAX_NEW_TOKENS, do_sample=False)
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self.processor.decode(new_tokens, skip_special_tokens=True).strip()


def load_model() -> Captioner:
    return Captioner()


def caption_clip(captioner, path: Path, start: float, end: float, prompt: str | None = None,
                 max_new_tokens: int | None = None) -> str:
    images = frames.clip_frames(path, start, end, FRAMES, FRAME_MAX_SIDE)
    if not images:
        raise RuntimeError(f"no frames decoded for {start:.2f}-{end:.2f}s")
    if prompt is None and max_new_tokens is None:  # the stage's call, as before
        return captioner.caption(images, len(images) / (end - start))
    return captioner.caption(images, len(images) / (end - start), prompt=prompt,
                             max_new_tokens=max_new_tokens)
