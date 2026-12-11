#!/usr/bin/env python3
"""Verify one Vidu avatar output: streams, duration, motion timing, lip proxy.

Run with the Vidu venv: ../.venv/bin/python verify_case.py ...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from PIL import Image

import imageio_ffmpeg

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True)


def probe(video: Path) -> dict:
    proc = run([FFMPEG, "-hide_banner", "-i", str(video)])
    text = proc.stderr
    info = {"raw": text}
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Duration:"):
            hh, mm, ss = line.split(",")[0].split()[1].split(":")
            info["duration"] = int(hh) * 3600 + int(mm) * 60 + float(ss)
        if "Video: h264" in line and "fps" in line:
            parts = [p.strip() for p in line.split(",")]
            for part in parts:
                if part.endswith("fps"):
                    info["fps"] = float(part.split()[0])
                if "x" in part and part.replace("x", "").isdigit():
                    info["resolution"] = part
        if "Audio: aac" in line:
            info["audio"] = line.strip()
    return info


def contact_sheet(video: Path, out: Path, fps: float = 1.0, cols: int = 5) -> None:
    rows = int(np.ceil(30 * fps / cols))
    vf = f"fps={fps},scale=240:-1,tile={cols}x{rows}"
    run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", vf, "-frames:v", "1", str(out)])


def mouth_strip(video: Path, out: Path, width: int, height: int, fps: float = 3.0) -> None:
    x = int(width * 0.27)
    y = int(height * 0.17)
    w = int(width * 0.46)
    h = int(height * 0.27)
    frames = int(30 * fps)
    cols = 10
    rows = int(np.ceil(frames / cols))
    vf = (f"fps={fps},crop={w}:{h}:{x}:{y},scale=160:-1,tile={cols}x{rows}")
    run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", vf, "-frames:v", "1", str(out)])


def frames(video: Path, outdir: Path, fps: float = 4.0, extra: str = "") -> list[Path]:
    outdir.mkdir(parents=True, exist_ok=True)
    vf = f"fps={fps}" + (f",{extra}" if extra else "") + ",scale=96:-1"
    run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vf", vf, str(outdir / "f_%04d.png")])
    return sorted(outdir.glob("f_*.png"))


def audio_envelope(video: Path, tmp: Path, window: float = 0.5) -> np.ndarray:
    wav = tmp / "a.wav"
    run([FFMPEG, "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
         "-vn", "-ac", "1", "-ar", "16000", str(wav)])
    data, sr = sf.read(str(wav), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    step = int(window * sr)
    n = len(data) // step
    rms = np.array([
        float(np.sqrt(np.mean(data[i * step:(i + 1) * step] ** 2) + 1e-12))
        for i in range(n)
    ])
    return rms


def frame_diff(files: list[Path], fps: float = 4.0, window: float = 0.5) -> np.ndarray:
    step = max(1, int(round(window * fps)))
    series = []
    prev = None
    for path in files:
        arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
        if prev is not None:
            series.append(float(np.abs(arr - prev).mean()))
        prev = arr
    series = np.array(series)
    n = len(series) // step
    return series[:n * step].reshape(n, step).mean(axis=1)


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if a.std() < 1e-6 or b.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--outdir", type=Path, required=True)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    info = probe(args.video)
    width, height = 768, 1376
    if "resolution" in info:
        w, h = info["resolution"].split("x")
        width, height = int(w), int(h)

    contact_sheet(args.video, args.outdir / "contact_sheet.jpg")
    mouth_strip(args.video, args.outdir / "mouth_strip.jpg", width, height)

    segments = json.loads(args.prompt.read_text(encoding="utf-8"))
    bounds = [seg["time_range"] for seg in segments]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        files = frames(args.video, tmp / "full", fps=4.0)
        motion = frame_diff(files, fps=4.0, window=0.5)
        crop = (f"crop={int(width*0.46)}:{int(height*0.27)}:"
                f"{int(width*0.27)}:{int(height*0.17)}")
        mouth_files = frames(args.video, tmp / "mouth", fps=4.0, extra=crop)
        mouth_motion = frame_diff(mouth_files, fps=4.0, window=0.5)
        audio = audio_envelope(args.video, tmp, window=0.5)

    n = min(len(motion), len(audio))
    r = pearson(motion[:n], audio[:n])
    m = min(len(mouth_motion), len(audio))
    r_mouth = pearson(mouth_motion[:m], audio[:m])

    rows = []
    for start, end in bounds:
        i0, i1 = int(start / 0.5), int(end / 0.5)
        rows.append({
            "start": start, "end": end,
            "motion": round(float(motion[i0:i1].mean()), 2) if i1 > i0 else 0.0,
            "audio_rms": round(float(audio[i0:i1].mean()), 4) if i1 > i0 else 0.0,
        })

    summary = {
        "video": str(args.video),
        "duration": info.get("duration"),
        "fps": info.get("fps"),
        "resolution": info.get("resolution", f"{width}x{height}"),
        "audio_stream": info.get("audio"),
        "segments": rows,
        "pearson_motion_audio": round(r, 3),
        "pearson_mouth_audio": round(r_mouth, 3),
        "motion_series": [round(float(v), 2) for v in motion],
        "mouth_series": [round(float(v), 2) for v in mouth_motion],
        "audio_series": [round(float(v), 4) for v in audio],
    }
    (args.outdir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    duration = info.get("duration", 0.0)
    checks = [
        ("duration", abs(duration - args.duration) <= 0.15, f"{duration}s vs {args.duration}s"),
        ("fps", abs(info.get("fps", 0) - 24.0) < 0.01, str(info.get("fps"))),
        ("resolution", summary["resolution"] == "768x1376", summary["resolution"]),
        ("audio", bool(info.get("audio")), info.get("audio", "missing")),
    ]

    lines = [f"# Report: {args.video.parent.name}", ""]
    lines.append("## 技术校验")
    for name, ok, detail in checks:
        lines.append(f"- {'PASS' if ok else 'FAIL'} `{name}`: {detail}")
    lines += ["", "## 每段动作强度（帧差均值）与音频包络", "",
              "| 段 | 时间 | 动作强度 | 音频 RMS |", "| --- | --- | --- | --- |"]
    for row in rows:
        lines.append(f"| {row['start']}-{row['end']} | {row['end']-row['start']}s | "
                     f"{row['motion']} | {row['audio_rms']} |")
    lines += ["", f"- 全帧帧差-音频包络相关系数（0.5s 窗）：**{r:.3f}**",
              f"- 面部区域帧差-音频包络相关系数（口型代理）：**{r_mouth:.3f}**", "",
              "## 人工检查", "",
              "- [ ] 口型：闭唇是否落在语音停顿处，开口幅度是否随语音起伏",
              "- [ ] 身份/服装/背景是否稳定，无跳变",
              "- [ ] 指令：每段动作是否在段起点 +0.5~1.0s 内出现（对照 metrics.json 中 motion 曲线）",
              "- [ ] 构图：头部/手部/脚部是否被裁切",
              "- [ ] 道具：是否唯一、是否随手移动、有无穿模",
              "- [ ] 画面：无新增字幕/水印，源图文字是否保真", "",
              "图片：`contact_sheet.jpg`（1fps 全片）、`mouth_strip.jpg`（3fps 面部条带）", ""]
    (args.outdir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    print(json.dumps({k: summary[k] for k in
                      ("duration", "fps", "resolution",
                       "pearson_motion_audio", "pearson_mouth_audio")},
                     ensure_ascii=False))
    print("checks:", ", ".join(f"{n}={'ok' if ok else 'FAIL'}" for n, ok, _ in checks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
