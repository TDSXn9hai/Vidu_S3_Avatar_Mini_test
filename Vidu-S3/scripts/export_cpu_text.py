"""Pack the T5Gemma encoder to Denos-S3 CPU INT8 safetensors.

Usage:
  python scripts/export_cpu_text.py <destination> <source-dir>
"""
from __future__ import annotations

from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

# Make the package importable when run from Vidu-S3/.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.text_encoder.t5gemma import _pack_rows  # noqa: E402


def export(source_dir: Path, dest: Path) -> None:
    source_dir = Path(source_dir)
    dest = Path(dest)
    if dest.exists():
        raise FileExistsError(dest)
    index = source_dir / "model.safetensors.index.json"
    shards = []
    if index.is_file():
        import json
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted({source_dir / name for name in weight_map.values()})
    else:
        single = source_dir / "model.safetensors"
        if single.is_file():
            shards = [single]
    if not shards:
        raise FileNotFoundError(f"No model safetensors found in {source_dir}")

    torch.set_num_threads(8)
    state = {}
    from safetensors import safe_open
    for shard in shards:
        print(f"Packing {shard.name}", flush=True)
        with safe_open(shard, framework="pt", device="cpu") as src:
            for key in src.keys():
                if not key.startswith("model.encoder."):
                    # Official T5Gemma shards also contain decoder/LM-head weights.
                    continue
                name = key.removeprefix("model.encoder.")
                if name in state or not name.endswith(".weight"):
                    raise ValueError(f"Unexpected T5Gemma key: {key}")
                value = src.get_tensor(key).bfloat16()
                if value.ndim == 2:
                    state[name], state[name.removesuffix("weight") + "scale"] = _pack_rows(value)
                else:
                    state[name] = value.clone()
                del value
    dest.parent.mkdir(parents=True, exist_ok=True)
    save_file(state, dest, metadata={"format": "vidu-t5-int8-v1"})
    print(f"Saved {dest} ({dest.stat().st_size / 2**30:.2f} GiB)", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: export_cpu_text.py <destination> <source-dir>")
    export(Path(sys.argv[2]), Path(sys.argv[1]))
