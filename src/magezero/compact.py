import argparse
import gzip
import os
import shutil
import tempfile
from pathlib import Path

import torch
from pyroaring import BitMap

try:
    from model import (
        ACTIONS_MAX,
        COMPACT_CHECKPOINT_FORMAT,
        GLOBAL_MAX,
        NetTransformer,
        load_model,
        model_from_checkpoint,
    )
except ImportError:
    from magezero.model import (
        ACTIONS_MAX,
        COMPACT_CHECKPOINT_FORMAT,
        GLOBAL_MAX,
        NetTransformer,
        load_model,
        model_from_checkpoint,
    )


def load_ignore(path: Path) -> BitMap:
    with path.open("rb") as f:
        return BitMap.deserialize(f.read())


def kept_feature_ids(ignore: BitMap, global_max: int = GLOBAL_MAX) -> torch.Tensor:
    kept = BitMap(range(global_max)) - ignore
    return torch.tensor(list(kept), dtype=torch.long)


def extract_gzip_to_temp(path: Path, temp_dir: Path) -> Path:
    fd, name = tempfile.mkstemp(prefix=path.stem + ".", suffix=".pt", dir=temp_dir)
    os.close(fd)
    out = Path(name)
    with gzip.open(path, "rb") as f_in, out.open("wb") as f_out:
        shutil.copyfileobj(f_in, f_out, length=16 * 1024 * 1024)
    return out


def load_checkpoint_for_conversion(path: Path, temp_dir: Path):
    temp_pt = None
    if path.suffix == ".gz":
        temp_pt = extract_gzip_to_temp(path, temp_dir)
        checkpoint = load_model(temp_pt, map_location="cpu", mmap=True)
    else:
        checkpoint = load_model(path, map_location="cpu", mmap=True)
    return checkpoint, temp_pt


def build_compact_checkpoint(checkpoint: dict, feature_ids: torch.Tensor, global_max: int = GLOBAL_MAX) -> dict:
    if checkpoint.get("format") == COMPACT_CHECKPOINT_FORMAT:
        return checkpoint

    state_dict = checkpoint["model_state_dict"]
    compact_state = {}
    for name, tensor in state_dict.items():
        if name == "embedding.weight":
            compact_state[name] = tensor.index_select(0, feature_ids).contiguous()
        else:
            compact_state[name] = tensor.detach().cpu().clone()

    return {
        "format": COMPACT_CHECKPOINT_FORMAT,
        "epoch": checkpoint.get("epoch"),
        "model_state_dict": compact_state,
        "feature_ids": feature_ids.contiguous(),
        "global_max": global_max,
        "policy_size_A": ACTIONS_MAX,
        "avg_p_loss": checkpoint.get("avg_p_loss"),
        "avg_v_loss": checkpoint.get("avg_v_loss"),
    }


def save_gzipped_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp)
    with tmp.open("rb") as f_in, gzip.open(path, "wb", compresslevel=1) as f_out:
        shutil.copyfileobj(f_in, f_out, length=16 * 1024 * 1024)
    tmp.unlink()


def compact_model(model_path: Path, ignore_path: Path, output_path: Path, temp_dir: Path) -> dict:
    ignore = load_ignore(ignore_path)
    feature_ids = kept_feature_ids(ignore)
    checkpoint, temp_pt = load_checkpoint_for_conversion(model_path, temp_dir)
    try:
        compact_checkpoint = build_compact_checkpoint(checkpoint, feature_ids)
        save_gzipped_checkpoint(compact_checkpoint, output_path)
    finally:
        if temp_pt is not None and temp_pt.exists():
            temp_pt.unlink()

    original_size = model_path.stat().st_size
    compact_size = output_path.stat().st_size
    return {
        "ignored_features": len(ignore),
        "kept_features": int(feature_ids.numel()),
        "original_size": original_size,
        "compact_size": compact_size,
        "size_ratio": compact_size / original_size,
        "output_path": str(output_path),
    }


def verify_compact_remap(compact_path: Path, sample_count: int = 32, features_per_sample: int = 24) -> dict:
    checkpoint = load_model(compact_path, map_location="cpu")
    compact = model_from_checkpoint(checkpoint, "cpu").eval()

    reference = NetTransformer(int(checkpoint["feature_ids"].numel()), ACTIONS_MAX).eval()
    reference.load_state_dict(checkpoint["model_state_dict"])

    feature_ids = checkpoint["feature_ids"]
    generator = torch.Generator().manual_seed(0)
    rows = torch.randint(0, feature_ids.numel(), (sample_count, features_per_sample), generator=generator)
    raw_indices = feature_ids[rows.reshape(-1)].long()
    compact_indices = rows.reshape(-1).long()
    offsets = torch.arange(0, sample_count * features_per_sample, features_per_sample, dtype=torch.long)

    with torch.no_grad():
        compact_out = compact(raw_indices, offsets)
        reference_out = reference(compact_indices, offsets)

    max_abs_diff = max(float((a - b).abs().max().item()) for a, b in zip(compact_out, reference_out))
    return {
        "sample_count": sample_count,
        "features_per_sample": features_per_sample,
        "max_abs_diff": max_abs_diff,
    }


def main():
    parser = argparse.ArgumentParser(description="Build a compact inference checkpoint from a MageZero checkpoint.")
    parser.add_argument("--deck", default=None)
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--ignore-path", default=None)
    parser.add_argument("--output-path", default=None)
    parser.add_argument("--temp-dir", default=".mz_tmp")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    if args.deck and args.version is not None:
        model_dir = Path("models") / args.deck / f"ver{args.version}"
        model_path = Path(args.model_path) if args.model_path else model_dir / "model.pt.gz"
        ignore_path = Path(args.ignore_path) if args.ignore_path else model_dir / "ignore.roar"
        output_path = Path(args.output_path) if args.output_path else model_dir / "model.compact.pt.gz"
    else:
        if not args.model_path or not args.ignore_path:
            parser.error("provide --deck/--version or explicit --model-path and --ignore-path")
        model_path = Path(args.model_path)
        ignore_path = Path(args.ignore_path)
        output_path = Path(args.output_path) if args.output_path else model_path.with_name("model.compact.pt.gz")

    temp_dir = Path(args.temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    stats = compact_model(model_path, ignore_path, output_path, temp_dir)
    print(
        "Compacted model: "
        f"kept={stats['kept_features']} ignored={stats['ignored_features']} "
        f"size={stats['compact_size']} ratio={stats['size_ratio']:.4f} "
        f"output={stats['output_path']}"
    )

    if not args.no_verify:
        verify_stats = verify_compact_remap(output_path)
        print(
            "Remap verification: "
            f"samples={verify_stats['sample_count']} "
            f"features_per_sample={verify_stats['features_per_sample']} "
            f"max_abs_diff={verify_stats['max_abs_diff']:.8g}"
        )


if __name__ == "__main__":
    main()
