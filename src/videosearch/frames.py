"""Frame decoding with ffmpeg: single frames, evenly spaced frames per clip, thumbnails."""

from __future__ import annotations

import functools
import struct
import subprocess
from pathlib import Path

import numpy as np

THUMB_MAX_SIDE = 480
THUMB_QUALITY = 85


def scale_filter(max_side: int) -> str:
    """ffmpeg scale filter: long side at most `max_side`, never upscaled, even sizes."""
    return (f"scale='if(gte(iw,ih),min({max_side},iw),-2)'"
            f":'if(gte(iw,ih),-2,min({max_side},ih))'")


def _ffmpeg_bmps(args: list[str], what: str) -> list[bytes]:
    # `-max_error_rate 1`: frames that fail to decode (a damaged file) are skipped instead of
    # failing the whole run; a range with no decodable frame then gives no frames.
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-max_error_rate", "1", *args,
         "-f", "image2pipe", "-c:v", "bmp", "-"],
        capture_output=True,
        process_group=0,  # Ctrl-C in the terminal stops the run, not this decode
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg {what} failed: {proc.stderr.decode(errors='replace')[-500:]}")
    return split_bmps(proc.stdout)


def split_bmps(buf: bytes) -> list[bytes]:
    """Split a stream of concatenated BMP files (each header holds its size)."""
    out, i = [], 0
    while i + 6 <= len(buf):
        if buf[i:i + 2] != b"BM":
            raise ValueError(f"not a BMP stream at byte {i}")
        size = struct.unpack_from("<I", buf, i + 2)[0]
        out.append(buf[i:i + size])
        i += size
    return out


def _decode(bmp: bytes) -> np.ndarray:
    import cv2

    return cv2.imdecode(np.frombuffer(bmp, np.uint8), cv2.IMREAD_COLOR)


def extract_frame(path: Path, t: float, max_side: int) -> np.ndarray | None:
    """Decode one frame at `t` seconds as a BGR array (None past the last frame)."""
    bmps = _ffmpeg_bmps(["-ss", f"{t:.3f}", "-i", str(path), "-frames:v", "1",
                         "-vf", scale_filter(max_side)], f"frame at {t:.3f}s")
    if not bmps:
        return None
    img = _decode(bmps[0])
    size = fixed_size(path, max_side)
    if size is not None and not near((img.shape[1], img.shape[0]), size):
        # A stream whose picture size changes from frame to frame: stretch to the declared size
        # (as a player with a fixed window shows it), as `clip_frames` does.
        import cv2

        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img


def clip_frames(path: Path, start: float, end: float, n: int, max_side: int) -> list[np.ndarray]:
    """`n` evenly spaced BGR frames from [start, end), at the middle of n equal slots.

    One ffmpeg pass: seek to the first slot's middle and resample to n/duration fps.
    `eof_action=pass` keeps the last frame when the clip ends at the end of the file.
    If the source has fewer frames than requested (low frame rate, very short clip),
    ffmpeg can still come up one short; the last frame is then repeated.
    """
    dur = end - start
    if dur <= 0 or n <= 0:
        return []
    step = dur / n

    def run(pre: list[str], scale: str) -> list[bytes]:
        return _ffmpeg_bmps(
            [*pre, "-ss", f"{start + step / 2:.3f}", "-t", f"{dur - step / 2:.3f}",
             "-i", str(path), "-vf", f"fps={n / dur:.6f}:eof_action=pass,{scale}",
             "-frames:v", str(n)],
            f"{n} frames at {start:.2f}-{end:.2f}s",
        )

    bmps = run([], scale_filter(max_side))
    size = fixed_size(path, max_side)
    if size is not None and (len(bmps) < n - 1 or any(not near(bmp_size(b), size) for b in bmps)):
        # A stream whose picture size changes from frame to frame (some web videos change it on
        # every frame) makes ffmpeg rebuild the filters at each change: the fps filter then
        # drops nearly every frame, or repeats one odd-sized frame. Keep the filters and scale
        # every frame to the stream's declared size.
        again = run(["-reinit_filter", "0"], f"scale={size[0]}:{size[1]}")
        if len(again) >= len(bmps):
            bmps = again
    images = [_decode(b) for b in bmps]
    if images:
        images += [images[-1]] * (n - len(images))
    return images


def bmp_size(bmp: bytes) -> tuple[int, int]:
    """(width, height) from a BMP header."""
    w, h = struct.unpack_from("<ii", bmp, 18)
    return w, abs(h)


def near(a: tuple[int, int], b: tuple[int, int], tol: int = 2) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def fixed_size(path: Path, max_side: int) -> tuple[int, int] | None:
    """The video stream's declared size (after rotation) scaled as `scale_filter` would, with
    even sides; None if it can't be read."""
    from .probe import ProbeError, probe

    try:
        info = _probe_cached(str(path), path.stat().st_mtime_ns, probe)
    except (OSError, ProbeError, ValueError):
        return None
    w, h = info.width, info.height
    if not w or not h or w <= 0 or h <= 0:
        return None
    scale = min(1.0, max_side / max(w, h))
    return max(2, round(w * scale / 2) * 2), max(2, round(h * scale / 2) * 2)


@functools.lru_cache(maxsize=64)
def _probe_cached(path: str, mtime_ns: int, probe):
    return probe(Path(path))[0]


def save_thumb(img: np.ndarray, dest: Path, max_side: int = THUMB_MAX_SIDE) -> None:
    """Write a JPEG thumbnail of a BGR frame, long side at most `max_side`."""
    import cv2

    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, THUMB_QUALITY])
    if not ok:
        raise RuntimeError(f"could not encode thumbnail {dest.name}")
    dest.write_bytes(buf.tobytes())
