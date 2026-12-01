"""Rebuild the five spatial benchmark snapshots from the upstream release files."""

import json
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict, load_from_disk
from huggingface_hub import snapshot_download


def load_snapshot(repo_id, subset=None, *, source_dir=None, token=None, cache_dir=None):
    """Read a pinned Hub snapshot or an existing local copy of its original files."""
    if repo_id == "ZhengyanShi/StepGame":
        revision = "6d859381dfd518cae3f073b268aaa323bf4dcf04"
        files = {"train": "train.jsonl", "validation": "valid.jsonl", "test": "test.jsonl"}
    elif repo_id == "tasksource/spartqa-mchoice":
        revision = "d29ba456044649c3c2fe29c5ff429c3e6d80a97b"
        files = {s: f"spartqa_CO_{s}.jsonl" for s in ("train", "validation", "test")}
    elif repo_id == "tasksource/SpaRTUN":
        revision = "925d542debb108770fe9802f18252d8bca26e70f"
        files = {s: f"data/{s}-*.parquet" for s in ("train", "dev", "test")}
    elif repo_id == "tasksource/SpaceNLI":
        revision = "4755020cda14b4ca1f7d464430aa72b3acb8eadb"
        files = {"train": "data/train-*.parquet"}
    elif repo_id == "UKPLab/sparp" and subset == "SpaRP-PS3 (StepGame-Ext-01)":
        revision = "2706ed464416758c67a09716ed0262c880ee6bdd"
        files = {
            s: f"sparp/SpaRP (StepGame)/PS3/{name}.json"
            for s, name in (("train", "train"), ("validation", "val"), ("test", "test"))
        }
    else:
        raise ValueError(f"Unsupported benchmark snapshot: {repo_id} {subset or ''}")

    root = (
        Path(source_dir)
        if source_dir
        else Path(
            snapshot_download(
                repo_id,
                repo_type="dataset",
                revision=revision,
                token=token,
                cache_dir=cache_dir,
                allow_patterns=list(files.values()),
            )
        )
    )
    result = DatasetDict()
    for split, pattern in files.items():
        paths = sorted(root.glob(pattern))
        if not paths:
            raise FileNotFoundError(f"No {split} source matching {pattern} under {root}")
        if pattern.endswith(".parquet"):
            if len(paths) != 1:
                raise ValueError(f"Expected one shard in the pinned snapshot for {split}")
            result[split] = Dataset(pq.read_table(paths[0]))
            continue
        with paths[0].open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream] if pattern.endswith(".jsonl") else json.load(stream)
        if repo_id == "ZhengyanShi/StepGame":
            for row in rows:
                row["k_hop"] = int(row["k_hop"])
        if repo_id == "UKPLab/sparp":
            for row in rows:
                row.update(
                    story=row["context"],
                    q_type=row["question_type"],
                    answer=row["targets"],
                    candidate_answers=row["target_choices"],
                )
        result[split] = Dataset.from_list(rows)
    return result, revision


def verify_snapshot(candidate, reference_path):
    """Compare split names, columns, row order and every field against a saved snapshot."""
    reference = load_from_disk(str(reference_path))
    if set(reference) != set(candidate):
        raise ValueError("Split names differ from the reference snapshot")
    for split, rows in candidate.items():
        frozen = reference[split]
        if len(rows) != len(frozen) or set(rows.column_names) != set(frozen.column_names):
            raise ValueError(f"{split}: row count or columns differ")
        for start in range(0, len(rows), 1024):
            left = rows[start : start + 1024]
            right = frozen[start : start + 1024]
            for name in rows.column_names:
                if left[name] != right[name]:
                    offset = next(i for i, (a, b) in enumerate(zip(left[name], right[name])) if a != b)
                    raise ValueError(f"{split} row {start + offset}: values differ in {name}")
