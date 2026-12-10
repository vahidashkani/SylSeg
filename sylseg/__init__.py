"""SylSeg: Syllable Segmentation with Foundation Models."""

from .inference import process_subject

from .checkpoints import (
    download_checkpoint,
    list_checkpoint_versions,
    DEFAULT_MODEL_VERSION,
)

__version__ = "0.1.0"

__all__ = [
    "process_subject",
    "download_checkpoint",
    "list_checkpoint_versions",
    "DEFAULT_MODEL_VERSION",
]
