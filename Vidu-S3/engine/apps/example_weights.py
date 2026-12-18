"""Resolve the bundled examples' components from a local export or the Studio Hub cache."""

from dataclasses import dataclass
import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
import yaml

from .checkpoint_manifest import read_export_manifest


@dataclass(frozen=True)
class ExampleWeights:
    root: Path
    text_encoder: Path
    video_vae: Path
    wav2vec: Path | None

    @classmethod
    def local(cls, root: Path, task: str) -> "ExampleWeights":
        return cls(root, root / "local/text_encoder", root / "local/video_vae/Wan2.2_VAE.pth",
                   root / "local/wav2vec" if task == "avatar" else None)

    def backbone(self, task: str, variant: str) -> Path:
        return self.root / f"{task}-{variant}/backbone/quantized"

    def refiner(self, task: str) -> Path:
        return self.root / "refiner" / task / "quantized"

    def check(self, task: str, variant: str) -> None:
        cfg = {}
        cfg_path = Path(__file__).resolve().parents[2] / "configs/engine" / (
            f"{task}_mini_infer.yaml" if variant == "mini" else f"{task}_infer.yaml")
        if cfg_path.is_file():
            cfg = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("text_encoder", {})
        packed = cfg.get("packed_encoder")
        files = [self.video_vae, self.root / "lightvae/decoder.safetensors",
                 self.text_encoder / "config.json"]
        if not (self.text_encoder / "tokenizer.json").is_file():
            files.append(self.text_encoder / "tokenizer.model")
        model_dirs = []
        if packed:
            packed_path = Path(packed)
            files.append(packed_path if packed_path.is_absolute() else self.text_encoder / packed_path.name)
        else:
            model_dirs.append(self.text_encoder)
        if self.wav2vec:
            files.extend([self.wav2vec / "config.json", self.wav2vec / "preprocessor_config.json",
                          self.root / "audio_vae/config.json", self.root / "audio_vae/model.safetensors"])
            model_dirs.append(self.wav2vec)
        for directory, kind in ((self.backbone(task, variant), variant), (self.refiner(task), "refiner")):
            read_export_manifest(directory, task, kind)
            files.append(directory / "config.json")
            model_dirs.append(directory)
        for directory in model_dirs:
            index = directory / "model.safetensors.index.json"
            if index.is_file():
                shards = json.loads(index.read_text())["weight_map"].values()
                files.extend(directory / name for name in set(shards))
            else:
                files.append(directory / "model.safetensors")
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(f"Missing model file: {path}")


def _hub_weights(task: str, variant: str, *, local_files_only: bool) -> ExampleWeights:
    configs = Path(__file__).resolve().parents[2] / "configs/engine"
    preset = f"{task}_mini" if variant == "mini" else task
    config_path = configs / f"{preset}_infer.yaml"
    cfg = yaml.safe_load(config_path.read_text())
    patterns = [f"{cfg[name]['subfolder']}/*" for name in ("transformer", "refiner")]
    light = cfg["lightvae"]
    patterns.append(f"{light['subfolder']}/{light['filename']}")
    if task == "avatar":
        patterns.extend(f"{cfg['audio_vae']['subfolder']}/{file}" for file in ("config.json", "model.safetensors"))
    root = snapshot_download(cfg["transformer"]["path"], allow_patterns=patterns, local_files_only=local_files_only)

    def encoder(name: str) -> Path:
        return Path(snapshot_download(cfg[name]["path"], allow_patterns=["*.json", "*.model", "model*.safetensors"],
                                      local_files_only=local_files_only))

    video = cfg["video_vae"]
    vae = hf_hub_download(video["path"], video["filename"], local_files_only=local_files_only)
    weights = ExampleWeights(Path(root), encoder("text_encoder"), Path(vae),
                             encoder("wav2vec") if task == "avatar" else None)
    weights.check(task, variant)
    return weights


def resolve_weights(task: str, variant: str, *, model_root: Path | None,
                    download_only: bool, check_only: bool) -> ExampleWeights:
    if model_root is not None:
        weights = ExampleWeights.local(model_root, task)
        weights.check(task, variant)
        return weights
    if download_only:
        return _hub_weights(task, variant, local_files_only=False)

    # Prefer the same snapshot Studio uses, even in a checkout with older local exports.
    try:
        return _hub_weights(task, variant, local_files_only=True)
    except FileNotFoundError:
        if Path("models").is_dir():
            weights = ExampleWeights.local(Path("models"), task)
            try:
                weights.check(task, variant)
                return weights
            except FileNotFoundError:
                pass
        if check_only:
            raise
    return _hub_weights(task, variant, local_files_only=False)
