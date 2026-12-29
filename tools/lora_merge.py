#!/usr/bin/env python3
"""Merge a LoRA adapter into a local BF16 checkpoint, offline.

The caller supplies local base/adapter snapshots and the expected adapter
SHA-256 explicitly. No model release, filesystem root or revision is built in.
Arithmetic matches PEFT's CPU ``safe_merge`` path:

    delta = (B.float() @ A.float() * lora_alpha / r).to(bfloat16)
    W     = W + delta

The output contains copied base metadata, rewritten shards, available adapter
tokenizer/config files, and a hash receipt in READY.json. Re-running on a
finished output verifies the receipt without rewriting the merge.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

from umrs.model_registry.conversion import (
    ConversionConfig,
    ConversionPipeline,
    ConversionType,
)

PREFIX = "base_model.model."
ADAPTER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "chat_template.jinja",
    "schema_config.json",
    "serving_config.json",
    "temperature_config.json",
    "provenance.json",
    "LICENSE",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def lora_pairs(adapter_tensors: dict) -> dict[str, tuple]:
    """Return base weight name -> (A, B) from PEFT adapter tensor names."""
    pairs: dict[str, tuple] = {}
    for name in adapter_tensors:
        if not name.endswith(".lora_A.weight"):
            continue
        stem = name[: -len(".lora_A.weight")]
        b_name = stem + ".lora_B.weight"
        if b_name not in adapter_tensors:
            raise SystemExit(f"adapter has {name} without {b_name}")
        base = (stem[len(PREFIX) :] if stem.startswith(PREFIX) else stem) + ".weight"
        pairs[base] = (adapter_tensors[name], adapter_tensors[b_name])
    return pairs


def _existing(out_dir: Path, adapter_sha: str) -> dict | None:
    ready = out_dir / "READY.json"
    if not ready.exists():
        return None
    saved = json.loads(ready.read_text())
    if saved.get("adapter_sha256") != adapter_sha:
        raise SystemExit(f"{out_dir} holds a different merge; use a fresh directory")
    try:
        ConversionPipeline.verify_result_manifest(
            saved["conversion_manifest"], out_dir, adapter_sha
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"existing merge receipt failed verification: {exc}") from exc
    print(f"verified existing merge: {out_dir}")
    return saved


def _fresh_partial(base_dir: Path, out_dir: Path) -> Path:
    partial = out_dir.with_name(out_dir.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)
    for item in base_dir.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, partial / item.name)
    return partial


def _merge_tensor(name: str, weight, pair: tuple, scale: float):
    a, b = pair
    if tuple(weight.shape) != (b.shape[0], a.shape[1]):
        raise SystemExit(f"{name}: base {tuple(weight.shape)} vs lora {b.shape[0]}x{a.shape[1]}")
    delta = (b.float() @ a.float() * scale).to(weight.dtype)
    return (weight + delta).contiguous()


def _merge_shards(base_dir: Path, partial: Path, shards: list[str], pairs: dict, scale: float):
    from safetensors.torch import load_file, save_file

    merged = 0
    for shard in shards:
        tensors = load_file(str(base_dir / shard))
        touched = [name for name in tensors if name in pairs]
        for name in touched:
            tensors[name] = _merge_tensor(name, tensors[name], pairs[name], scale)
        merged += len(touched)
        save_file(tensors, str(partial / shard), metadata={"format": "pt"})
        print(f"{shard}: {len(touched)} adapted", flush=True)
    if merged != len(pairs):
        raise SystemExit(f"merged {merged} of {len(pairs)} adapted weights")
    return merged


def _conversion_manifest(
    partial: Path, adapter_sha256: str, scale: float
) -> dict[str, object]:
    config = ConversionConfig(
        conversion_type=ConversionType.MERGE_LORA,
        lora_scale=scale,
    )
    outputs = []
    for path in sorted(partial.rglob("*")):
        if not path.is_file() or path == partial / "READY.json":
            continue
        outputs.append(
            {
                "path": path.relative_to(partial).as_posix(),
                "sha256": sha256(path),
                "size_bytes": path.stat().st_size,
            }
        )
    return ConversionPipeline.build_result_manifest(config, adapter_sha256, outputs)


def merge(base_dir: Path, adapter_dir: Path, out_dir: Path, *, adapter_sha256: str) -> dict:
    import torch
    from safetensors.torch import load_file

    adapter_file = adapter_dir / "adapter_model.safetensors"
    adapter_sha = sha256(adapter_file)
    if adapter_sha != adapter_sha256:
        raise SystemExit(f"adapter sha256 {adapter_sha} != pinned {adapter_sha256}")
    saved = _existing(out_dir, adapter_sha)
    if saved is not None:
        return saved

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(config["lora_alpha"]) / float(config["r"])
    pairs = lora_pairs(load_file(str(adapter_file)))
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    missing = sorted(set(pairs) - set(index))
    if missing:
        raise SystemExit(f"{len(missing)} adapted weights absent from the base: {missing[:3]}")

    partial = _fresh_partial(base_dir, out_dir)
    shards = sorted(set(index.values()))
    merged = _merge_shards(base_dir, partial, shards, pairs, scale)
    for name in ADAPTER_FILES:
        if (adapter_dir / name).exists():
            shutil.copy2(adapter_dir / name, partial / name)

    record = {
        "adapter_sha256": adapter_sha,
        "merged_weights": merged,
        "scale": scale,
        "precision": "bfloat16",
        "merge": "W + (B@A*alpha/r in fp32 -> bf16), PEFT safe_merge CPU arithmetic",
        "torch": torch.__version__,
        "shards": {shard: sha256(partial / shard) for shard in shards},
        "conversion_manifest": _conversion_manifest(partial, adapter_sha256, scale),
    }
    (partial / "READY.json").write_text(json.dumps(record, indent=2) + "\n")
    partial.rename(out_dir)
    print(f"merged {merged} weights -> {out_dir}")
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--adapter-sha256",
        required=True,
        help="expected adapter_model.safetensors SHA-256 (explicit; no built-in release pin)",
    )
    args = parser.parse_args(argv)
    merge(args.base, args.adapter, args.output, adapter_sha256=args.adapter_sha256)
    return 0


if __name__ == "__main__":
    sys.exit(main())
