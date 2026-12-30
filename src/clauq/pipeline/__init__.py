"""Settings, runs and method comparison on saved probabilities.

:class:`RunConfig` holds the checked settings, :func:`run_pipeline` runs them and
``clauq-run`` does the same from the command line. :func:`split_labels` makes one
stratified split to save and reuse, and :func:`compare` runs several methods on it.
"""

from ..conformal import conformal_sets
from ..metrics import classification_report, set_report
from .cli import main
from .comparison import DEFAULT_METHODS, Comparison, compare
from .config import RunConfig
from .runner import run_pipeline
from .split import LabelSplit, load_split, split_labels

__all__ = [
    "DEFAULT_METHODS",
    "Comparison",
    "LabelSplit",
    "RunConfig",
    "classification_report",
    "compare",
    "conformal_sets",
    "load_split",
    "main",
    "run_pipeline",
    "set_report",
    "split_labels",
]
