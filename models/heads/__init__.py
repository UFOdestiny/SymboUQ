"""Supervised claim-level UQ head registry.

Every head implements the `UncertaintyHeadBase` contract and returns a
`HeadOutput` (per-claim logits + optional learned trace logit). Unsupervised
baselines live in `models.unsup_heads`.
"""

from models.heads.base import HeadOutput as HeadOutput, UncertaintyHeadBase as UncertaintyHeadBase
from models.heads.constraint import (
    ConstraintOnlyHead,
    ConstraintNoConflictHead,
    ConstraintHead,
    NeuralSeqHead,
    ClaimSequenceHead as ClaimSequenceHead,
)
from models.heads.baselines import (
    FactoscopeHead,
    MLPHead,
    UHead,
)

HEAD_REGISTRY = {
    # Base scorers
    "constraint": ConstraintHead,
    "neural_seq": NeuralSeqHead,
    # Also accept head_type values stored in earlier checkpoints.
    "spatialmind": ConstraintHead,
    "constraint_spatialmind": ConstraintHead,
    "constraint_only": ConstraintOnlyHead,
    "spatialmind_neural": NeuralSeqHead,
    "constraint_no_conflict": ConstraintNoConflictHead,
    "uq": ConstraintHead,
    # Supervised baselines
    "factoscope": FactoscopeHead,
    "uhead": UHead,
    "luh_head": UHead,
    "mlp": MLPHead,
}


def build_head(head_type: str, feature_dim: int, num_classes: int = 1, **kwargs):
    """Factory: build a head by name.

    Unknown kwargs are tolerated (heads accept **kwargs), so callers can pass a
    superset of shape hyperparameters uniformly.
    """
    key = head_type.lower().replace("-", "_")
    if key not in HEAD_REGISTRY:
        raise ValueError(f"Unknown head type {head_type!r}. Available: {sorted(HEAD_REGISTRY)}")
    return HEAD_REGISTRY[key](feature_dim=feature_dim, num_classes=num_classes, **kwargs)


def is_registered(head_type: str) -> bool:
    return head_type.lower().replace("-", "_") in HEAD_REGISTRY
