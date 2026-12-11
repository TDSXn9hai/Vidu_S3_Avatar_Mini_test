#!/usr/bin/env python3
"""Synthesize a fixed-length Chinese test track with local PaddleSpeech models.

Must be run with /root/.paddlespeech/downloads/tts_venv/bin/python (paddlespeech
1.4.1 + paddle 2.6.2). Three compatibility shims are applied below:

1. numpy 2.x removed aliases (np.complex/float/int/bool/object/str);
2. the zh frontend is built with pypinyin instead of g2pW, because the official
   G2PWModel download URL is dead and bcebos is unreachable from this host;
3. make_pad_mask() chokes on 0-d tensors in paddle 2.6.2, so ilens is promoted
   to shape [1] before the original implementation runs.

Usage:
    tts_venv/bin/python tts_gen.py spec.json out.wav out.timing.json
"""

from __future__ import annotations

import json
import sys
import wave

import numpy as np

# --- shim 1: numpy 2.x removed the old scalar aliases -----------------------
for _name, _type in (("complex", complex), ("float", float), ("int", int),
                     ("bool", bool), ("object", object), ("str", str)):
    if not hasattr(np, _name):
        setattr(np, _name, _type)

import paddle
import yaml
from yacs.config import CfgNode

# --- shim 3: 0-d lengths -> shape [1] ---------------------------------------
import paddlespeech.t2s.modules.nets_utils as nets_utils

_original_make_pad_mask = nets_utils.make_pad_mask


def _make_pad_mask(lengths, xs=None, length_dim=-1):
    if not paddle.is_tensor(lengths):
        lengths = paddle.to_tensor([lengths], dtype="int64")
    elif lengths.ndim == 0:
        lengths = lengths.reshape([1])
    return _original_make_pad_mask(lengths, xs, length_dim)


def _make_non_pad_mask(lengths):
    return paddle.logical_not(_make_pad_mask(lengths))


nets_utils.make_pad_mask = _make_pad_mask
nets_utils.make_non_pad_mask = _make_non_pad_mask

from paddlespeech.t2s.exps.syn_utils import get_am_inference, get_voc_inference
from paddlespeech.t2s.frontend.zh_frontend import Frontend

AM_DIR = "/root/.paddlespeech/models/fastspeech2_csmsc-zh/1.0/fastspeech2_nosil_baker_ckpt_0.4"
VOC_DIR = "/root/.paddlespeech/models/hifigan_csmsc-zh/1.0/hifigan_csmsc_ckpt_0.1.1"
PHONES = f"{AM_DIR}/phone_id_map.txt"
SAMPLE_RATE = 24000
MIN_GAP = 0.05
TARGET_SECONDS = 30.0


def load_models():
    # --- shim 2: pypinyin frontend -------------------------------------
    frontend = Frontend(g2p_model="pypinyin", phone_vocab_path=PHONES)
    am = get_am_inference(
        am="fastspeech2_csmsc",
        am_config=CfgNode(yaml.safe_load(open(f"{AM_DIR}/default.yaml"))),
        am_ckpt=f"{AM_DIR}/snapshot_iter_76000.pdz",
        am_stat=f"{AM_DIR}/speech_stats.npy",
        phones_dict=PHONES,
    )
    voc = get_voc_inference(
        voc="hifigan_csmsc",
        voc_config=CfgNode(yaml.safe_load(open(f"{VOC_DIR}/default.yaml"))),
        voc_ckpt=f"{VOC_DIR}/snapshot_iter_2500000.pdz",
        voc_stat=f"{VOC_DIR}/feats_stats.npy",
    )
    # the model modules captured the unpatched helpers at import time
    for module in list(sys.modules.values()):
        if getattr(module, "__name__", "").startswith("paddlespeech"):
            if hasattr(module, "make_pad_mask"):
                module.make_pad_mask = _make_pad_mask
            if hasattr(module, "make_non_pad_mask"):
                module.make_non_pad_mask = _make_non_pad_mask
    return frontend, am, voc


def synthesize(frontend, am, voc, text: str) -> np.ndarray:
    ids = frontend.get_input_ids(text, merge_sentences=True, to_tensor=False)
    phones = paddle.to_tensor(np.array(ids["phone_ids"][0], dtype="int64"))
    mel = am(phones)
    audio = np.asarray(voc(mel), dtype=np.float32).reshape(-1)
    return audio


def main() -> int:
    spec_path, wav_path, timing_path = sys.argv[1:4]
    spec = json.loads(open(spec_path, encoding="utf-8").read())
    target = float(spec.get("target_seconds", TARGET_SECONDS))
    sentences = spec["sentences"]
    weights = spec.get("gap_weights") or [1.0] * len(sentences)
    if len(weights) != len(sentences):
        raise SystemExit("gap_weights must have one entry per sentence")

    frontend, am, voc = load_models()

    pieces = []
    for item in sentences:
        text = item["text"] if isinstance(item, dict) else item
        wav = synthesize(frontend, am, voc, text)
        pieces.append(wav)
        print(f"  {len(wav) / SAMPLE_RATE:6.2f}s  {text}", flush=True)

    speech = sum(len(p) / SAMPLE_RATE for p in pieces)
    available = target - speech
    if available < MIN_GAP * len(pieces) * 0.2:
        raise SystemExit(
            f"speech is {speech:.2f}s, only {available:.2f}s left for {len(pieces)} gaps"
        )
    weight_sum = sum(weights)
    gaps = [max(MIN_GAP, available * w / weight_sum) for w in weights]
    # renormalize so the track lands exactly on target
    scale = (target - speech) / sum(gaps)
    gaps = [g * scale for g in gaps]

    chunks = []
    timeline = []
    cursor = 0.0
    for index, piece in enumerate(pieces):
        start = cursor
        chunks.append(piece)
        cursor += len(piece) / SAMPLE_RATE
        timeline.append({
            "index": index + 1,
            "text": sentences[index]["text"] if isinstance(sentences[index], dict) else sentences[index],
            "start": round(start, 3),
            "end": round(cursor, 3),
        })
        chunks.append(np.zeros(int(round(gaps[index] * SAMPLE_RATE)), dtype=np.float32))
        cursor += gaps[index]

    audio = np.concatenate(chunks)
    target_samples = int(round(target * SAMPLE_RATE))
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)))
    audio = audio[:target_samples]

    peak = float(np.abs(audio).max())
    if peak > 0:
        audio = audio * (0.9 / peak)

    pcm = (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2")
    with wave.open(wav_path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm.tobytes())

    payload = {
        "sample_rate": SAMPLE_RATE,
        "duration": round(len(audio) / SAMPLE_RATE, 3),
        "speech_seconds": round(speech, 3),
        "gaps": [round(g, 3) for g in gaps],
        "sentences": timeline,
    }
    with open(timing_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(f"wrote {wav_path}: {payload['duration']}s, speech {payload['speech_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
