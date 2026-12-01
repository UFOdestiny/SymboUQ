#!/usr/bin/env python3
"""Prepare model weights and pinned benchmark splits for the SymboUQ pipeline."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATASETS_ROOT, HF_CACHE, MODELS_ROOT
from data.snapshots import load_snapshot, verify_snapshot
from datasets import load_from_disk
from huggingface_hub import snapshot_download


def is_model_downloaded(local_dir: str) -> bool:
    """Check config and all shards declared by a Hugging Face weight index."""
    root = Path(local_dir)
    if not (root / "config.json").is_file():
        return False
    for name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        index = root / name
        if index.is_file():
            try:
                shards = json.loads(index.read_text())["weight_map"].values()
                return bool(shards) and all((root / shard).is_file() for shard in set(shards))
            except (ValueError, KeyError, AttributeError):
                return False
    return any((root / name).is_file() for name in ("model.safetensors", "pytorch_model.bin"))


def prepare_dataset(args):
    target = args.datasets_root / (args.local_name or args.repo_id.split("/")[-1])
    destination = target / "hf_dataset"
    metadata = target / "dataset_info.json"
    if destination.is_dir() and metadata.is_file() and not args.force:
        if args.verify_against:
            verify_snapshot(load_from_disk(str(destination)), args.verify_against)
        print(f"Using {destination}")
        return

    data, revision = load_snapshot(
        args.repo_id, args.subset, source_dir=args.source_dir, token=os.environ.get("HF_TOKEN"), cache_dir=HF_CACHE
    )
    if args.verify_against:
        verify_snapshot(data, args.verify_against)
    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target) as work:
        stage = Path(work)
        data.save_to_disk(str(stage / "hf_dataset"))
        info = {
            "repo_id": args.repo_id,
            "subset": args.subset,
            "revision": revision,
            "splits": {name: len(rows) for name, rows in data.items()},
        }
        (stage / "dataset_info.json").write_text(json.dumps(info, indent=2) + "\n")
        # Readers see the completion marker only after both outputs are present.
        if metadata.exists():
            metadata.rename(stage / "old_info.json")
        if destination.exists():
            destination.rename(stage / "old_dataset")
        try:
            (stage / "hf_dataset").rename(destination)
            (stage / "dataset_info.json").replace(metadata)
        except OSError:
            if destination.exists():
                destination.rename(stage / "failed_dataset")
            if (stage / "old_dataset").exists():
                (stage / "old_dataset").rename(destination)
            if (stage / "old_info.json").exists():
                (stage / "old_info.json").replace(metadata)
            raise
    print(f"Prepared {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    model = commands.add_parser("model", help="Download a backbone or judge")
    model.add_argument("--repo_id", required=True)
    model.add_argument("--local_name")
    model.add_argument("--models_root", type=Path, default=Path(MODELS_ROOT))
    model.add_argument("--force", action="store_true")
    dataset = commands.add_parser("dataset", help="Prepare or verify a benchmark")
    dataset.add_argument("--repo_id", required=True)
    dataset.add_argument("--local_name")
    dataset.add_argument("--datasets_root", type=Path, default=Path(DATASETS_ROOT))
    dataset.add_argument("--subset")
    dataset.add_argument("--source_dir", type=Path, help="Existing upstream files for offline preparation")
    dataset.add_argument("--verify_against", type=Path, help="Reference Hugging Face DatasetDict on disk")
    dataset.add_argument("--force", action="store_true", help="Prepare a new copy even if a completed one exists")
    args = parser.parse_args()
    if args.command == "dataset":
        prepare_dataset(args)
        return
    target = args.models_root / (args.local_name or args.repo_id.split("/")[-1])
    if not args.force and is_model_downloaded(target):
        print(f"Using {target}")
        return
    snapshot_download(
        repo_id=args.repo_id, local_dir=target, token=os.environ.get("HF_TOKEN") or None, force_download=args.force
    )


if __name__ == "__main__":
    main()
