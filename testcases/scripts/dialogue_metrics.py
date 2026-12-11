#!/usr/bin/env python3
"""Split-frame motion into listening vs speaking windows for dialogue cases."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run(cmd):
    subprocess.run(cmd, check=True, capture_output=True)


def extract(video: Path, outdir: Path, extra: str = "", fps: float = 4.0) -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps}" + (f",{extra}" if extra else "") + ",scale=96:-1"
    run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", vf, str(outdir / "f_%04d.png")])
    return sorted(outdir.glob("f_*.png"))


def diff_series(files: list[Path]) -> np.ndarray:
    prev, out = None, []
    for path in files:
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        if prev is not None:
            out.append(float(np.abs(arr - prev).mean()))
        prev = arr
    return np.array(out)


def windows(series: np.ndarray, fps: float = 4.0, window: float = 0.5) -> np.ndarray:
    step = int(round(window * fps))
    n = len(series) // step
    return series[:n * step].reshape(n, step).mean(axis=1)


def main() -> int:
    video = Path(sys.argv[1])
    timing = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else video.parent / "dialogue_metrics.json"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        full = windows(diff_series(extract(video, tmp / "full")))
        mouth = windows(diff_series(extract(
            video, tmp / "mouth", extra="crop=353:371:207:234")))

    n = min(len(full), len(mouth))
    full, mouth = full[:n], mouth[:n]
    labels = []
    for i in range(n):
        t = i * 0.5 + 0.25
        speaking = any(s["start"] <= t < s["end"] for s in timing["sentences"])
        labels.append("speak" if speaking else "listen")
    labels = np.array(labels)

    def stat(name, mask):
        if mask.sum() == 0:
            return None
        return {
            "windows": int(mask.sum()),
            "mouth_motion": round(float(mouth[mask].mean()), 2),
            "full_motion": round(float(full[mask].mean()), 2),
        }

    data = {
        "video": str(video),
        "speak": stat("speak", labels == "speak"),
        "listen": stat("listen", labels == "listen"),
        "ratio_mouth_listen_over_speak": None,
        "series": [
            {"t": round(i * 0.5, 1), "label": str(labels[i]),
             "mouth": round(float(mouth[i]), 2), "full": round(float(full[i]), 2)}
            for i in range(n)
        ],
    }
    if data["speak"] and data["listen"] and data["speak"]["mouth_motion"] > 0:
        data["ratio_mouth_listen_over_speak"] = round(
            data["listen"]["mouth_motion"] / data["speak"]["mouth_motion"], 3)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: data[k] for k in ("speak", "listen",
                                          "ratio_mouth_listen_over_speak")},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
