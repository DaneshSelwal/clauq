"""Settings, runs and method comparison on saved probabilities.

:class:`RunConfig` holds the checked settings, :func:`run_pipeline` runs them and
``clauq-run`` does the same from the command line.
"""

from ..conformal import conformal_sets
from ..metrics import classification_report, set_report
from .cli import main
from .comparison import DEFAULT_METHODS, compare
from .config import RunConfig
from .runner import run_pipeline

__all__ = [
    "DEFAULT_METHODS",
    "RunConfig",
    "classification_report",
    "compare",
    "conformal_sets",
    "main",
    "run_pipeline",
    "set_report",
]
