"""Optional packages, imported only when a step needs them."""

from importlib import import_module


def require(module, extra="all"):
    """Import an optional package, or say which install line brings it."""
    try:
        return import_module(module)
    except ImportError as e:
        raise ImportError(
            f"This step needs {module.split('.')[0]}. Install it with: "
            f'pip install "clauq[{extra}]"'
        ) from e
