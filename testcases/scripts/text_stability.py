#!/usr/bin/env python3
"""Measure drift of on-screen text over a video, using ROI diffs vs frame 0."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Normalised ROIs for the avatar_example.png framing (768x1376 output).
TEXT_ROI = (0.61, 0.02, 0.99, 0.42)
CONTROL_ROI = (0.02, 0.10, 0.24, 0.45)


def extract(video: Path, outdir: Path, fps: float = 2.0):
    outdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", f"fps={fps}", str(outdir / "f_%04d.png")],
        check=True, capture_output=True)
    return sorted(outdir.glob("f_*.png"))


def crop(arr: np.ndarray, roi) -> np.ndarray:
    h, w = arr.shape[:2]
    x0, y0, x1, y1 = roi
    return arr[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def edge_var(gray: np.ndarray) -> float:
    img = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8))
    return float(np.asarray(img.filter(ImageFilter.FIND_EDGES)).std())


def main() -> int:
    video = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else video.parent / "text_stability.json"
    with tempfile.TemporaryDirectory() as tmpdir:
        files = extract(video, Path(tmpdir))
        frames = [np.asarray(Image.open(p).convert("L"), dtype=np.float32) for p in files]
    base = frames[0]
    base_text, base_ctrl = crop(base, TEXT_ROI), crop(base, CONTROL_ROI)
    series = []
    for index, frame in enumerate(frames):
        text, ctrl = crop(frame, TEXT_ROI), crop(frame, CONTROL_ROI)
        series.append({
            "t": round(index * 0.5, 1),
            "text_diff": round(float(np.abs(text - base_text).mean()), 2),
            "control_diff": round(float(np.abs(ctrl - base_ctrl).mean()), 2),
            "text_edge_std": round(edge_var(text), 2),
        })
    text_d = np.array([s["text_diff"] for s in series])
    ctrl_d = np.array([s["control_diff"] for s in series])
    payload = {
        "video": str(video),
        "frames": len(series),
        "text_diff_mean": round(float(text_d.mean()), 2),
        "text_diff_max": round(float(text_d.max()), 2),
        "control_diff_mean": round(float(ctrl_d.mean()), 2),
        "text_edge_std_start": series[0]["text_edge_std"],
        "text_edge_std_end": series[-1]["text_edge_std"],
        "normalised_drift": round(float(text_d.mean() / max(ctrl_d.mean(), 1e-3)), 2),
        "series": series,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: payload[k] for k in
                      ("text_diff_mean", "text_diff_max", "control_diff_mean",
                       "normalised_drift", "text_edge_std_start", "text_edge_std_end")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
