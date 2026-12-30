"""Settings, runs and method comparison on saved probabilities.

:class:`PipelineConfig` holds the settings of a full run, from the data files to the
Excel file, and :class:`RunConfig` those of a run on saved probabilities.
:func:`run_pipeline` runs both, and ``clauq-run`` does the same from the command line. :func:`split_labels` makes one
stratified split to save and reuse, and :func:`compare` runs several methods on it.
"""

from ..conformal import conformal_sets
from ..metrics import classification_report, set_report
from .cli import main
from .comparison import DEFAULT_METHODS, Comparison, compare
from .config import PipelineConfig, RunConfig
from .runner import PipelineResult, run_pipeline
from .split import LabelSplit, load_split, split_labels

__all__ = [
    "DEFAULT_METHODS",
    "Comparison",
    "LabelSplit",
    "PipelineConfig",
    "PipelineResult",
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
