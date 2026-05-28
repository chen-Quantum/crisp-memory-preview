"""CRISP — Cancellation-based Recall In Sparse suPerposition."""
from .method import CRISP
from .data import make_task
from .baselines import (
    OracleMemory, DenseVSA, SlidingWindow, Reservoir,
    VectorRetrieval, SummaryMemory, RandomMemory
)
from .metrics import evaluate

__all__ = [
    "CRISP", "make_task", "evaluate",
    "OracleMemory", "DenseVSA", "SlidingWindow", "Reservoir",
    "VectorRetrieval", "SummaryMemory", "RandomMemory",
]
