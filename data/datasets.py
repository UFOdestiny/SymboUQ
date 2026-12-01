"""
datasets.py - Task dataset registry.

Usage:
    from data.datasets import get_dataset, get_dataset_cls

    ds = get_dataset("stepgame", dataset_path="...", split="test")
    cls = get_dataset_cls("SpaRTQA")  # get class without instantiation
"""

from data.stepgame import (
    StepGameDataset,
    LABELS as LABELS,
    LABEL2ID as LABEL2ID,
    ID2LABEL as ID2LABEL,
    build_prompt as build_prompt,
    build_chat_messages as build_chat_messages,
)
from data.spartqa import SpaRTQADataset
from data.spartun import SpaRTUNDataset
from data.spacenli import SpaceNLIDataset
from data.sparp import SpaRPDataset
from data.base import BaseTaskDataset

DATASET_REGISTRY = {
    "stepgame": StepGameDataset,
    "StepGame": StepGameDataset,  # folder name alias
    "SpaRTQA": SpaRTQADataset,
    "spartqa": SpaRTQADataset,
    "SpartQA": SpaRTQADataset,  # folder name alias
    "spartun": SpaRTUNDataset,
    "SpaRTUN": SpaRTUNDataset,  # folder name alias
    "spacenli": SpaceNLIDataset,
    "SpaceNLI": SpaceNLIDataset,  # folder name alias
    "SpaRP": SpaRPDataset,
    "sparp": SpaRPDataset,
    "SpaRP_PS3": SpaRPDataset,
}


def get_dataset(name: str, **kwargs) -> BaseTaskDataset:
    """Instantiate a dataset by registry name.

    Args:
        name: Dataset name (e.g. "StepGame", "SpaRTQA").
        **kwargs: Passed to the dataset constructor.

    Returns:
        An instance of the requested dataset.
    """
    cls = DATASET_REGISTRY.get(name)
    if cls is None:
        available = ", ".join(sorted(set(DATASET_REGISTRY.keys())))
        raise ValueError(f"Unknown dataset: {name!r}. Available: {available}")
    return cls(**kwargs)


def get_dataset_cls(name: str) -> type:
    """Get dataset class by name (without instantiation).

    Useful for reading class-level attributes like eval_config, needs_judge, etc.
    """
    cls = DATASET_REGISTRY.get(name)
    if cls is None:
        available = ", ".join(sorted(set(DATASET_REGISTRY.keys())))
        raise ValueError(f"Unknown dataset: {name!r}. Available: {available}")
    return cls
