#!/usr/bin/env python3
"""Summarize per-stage latency from case{A..E}/avatar.json reports."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path


def steady(values: list[float], threshold: float) -> list[float]:
    """Exclude warm-up and prompt-switch outliers above threshold."""
    return [v for v in values if v <= threshold]


def summarize_case(report_path: Path) -> dict:
    data = json.loads(report_path.read_text(encoding="utf-8"))
    ranks = data.get("ranks") or []
    r0 = next((rank for rank in ranks if rank.get("rank") == 0), ranks[0] if ranks else {})
    coarse = {stage["name"]: float(stage["seconds"]) for stage in r0.get("stages", [])}
    timed: dict[str, list[float]] = {}
    for item in r0.get("timings", []):
        timed.setdefault(item["name"], []).append(float(item["seconds"]))
    backbone = [float(x["seconds"]) for x in r0.get("backbone_chunks", [])]
    refiner = [float(x["seconds"]) for x in r0.get("refiner_windows", [])]
    vae_decode = [float(x["vae_decode_seconds"]) for x in r0.get("refiner_windows", [])]
    feedback = [float(x["vae_feedback_encode_seconds"]) for x in r0.get("refiner_windows", [])]
    return {
        "case": report_path.parent.name,
        "status": data.get("status"),
        "total_seconds": float(data.get("seconds_after_process_group_init", 0.0)),
        "text_encode_seconds": sum(timed.get("text_encode", [])),
        "audio_encode_seconds": sum(timed.get("audio_encode", [])),
        "image_vae_encode_seconds": sum(timed.get("image_vae_encode", [])),
        "reference_vae_encode_seconds": sum(timed.get("reference_vae_encode", [])),
        "backbone_load_seconds": sum(timed.get("backbone_load", [])),
        "backbone_total_seconds": sum(backbone),
        "backbone_chunks": len(backbone),
        "backbone_first_seconds": backbone[0] if backbone else 0.0,
        "backbone_steady_mean_seconds": (
            statistics.mean(steady(backbone[1:], 0.9)) if len(backbone) > 1 else 0.0
        ),
        "backbone_switch_max_seconds": max(backbone[1:], default=0.0),
        "refiner_load_seconds": sum(timed.get("refiner_load", [])),
        "refiner_total_seconds": sum(refiner),
        "refiner_windows": len(refiner),
        "refiner_first_seconds": refiner[0] if refiner else 0.0,
        "refiner_steady_mean_seconds": (
            statistics.mean(steady(refiner[1:], 0.9)) if len(refiner) > 1 else 0.0
        ),
        "refiner_switch_max_seconds": max(refiner[1:], default=0.0),
        "vae_decode_total_seconds": sum(vae_decode),
        "vae_decode_mean_seconds": statistics.mean(vae_decode) if vae_decode else 0.0,
        "vae_feedback_total_seconds": sum(feedback),
        "vae_feedback_mean_seconds": statistics.mean(feedback) if feedback else 0.0,
        "output_mux_seconds": sum(timed.get("output_mux", [])),
        "coarse": coarse,
        "peaks_gib": {
            name: round(float(stage.get("peak_allocated_bytes", 0)) / 2**30, 2)
            for name, stage in ((s["name"], s) for s in r0.get("stages", []))
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, default=Path(__file__).resolve().parents[1] / "runs")
    parser.add_argument("--out", type=Path)
    parser.add_argument("cases", nargs="*", default=["A", "B", "C", "D", "E"])
    args = parser.parse_args()
    rows = []
    for case in args.cases:
        report = args.runs / f"case{case}" / "avatar.json"
        if report.is_file():
            rows.append(summarize_case(report))

    fields = [
        ("case", "case"),
        ("status", "status"),
        ("total", "total_seconds"),
        ("text", "text_encode_seconds"),
        ("audio", "audio_encode_seconds"),
        ("img_enc", "image_vae_encode_seconds"),
        ("ref_enc", "reference_vae_encode_seconds"),
        ("bb_total", "backbone_total_seconds"),
        ("bb_first", "backbone_first_seconds"),
        ("bb_steady", "backbone_steady_mean_seconds"),
        ("bb_switch_max", "backbone_switch_max_seconds"),
        ("r_total", "refiner_total_seconds"),
        ("r_first", "refiner_first_seconds"),
        ("r_steady", "refiner_steady_mean_seconds"),
        ("r_switch_max", "refiner_switch_max_seconds"),
        ("vae_dec_total", "vae_decode_total_seconds"),
        ("vae_dec_mean", "vae_decode_mean_seconds"),
        ("vae_fb_total", "vae_feedback_total_seconds"),
        ("mux", "output_mux_seconds"),
    ]
    header = [label for label, _ in fields]
    print("\t".join(header))
    for row in rows:
        print("\t".join(
            f"{row[key]:.3f}" if isinstance(row.get(key), float) else str(row.get(key, ""))
            for _, key in fields
        ))
    if args.out:
        args.out.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
