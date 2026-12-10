"""SylSeg: Syllable Segmentation with Foundation Models."""

from .inference import process_subject
from .config import OfflineConfig

from .checkpoints import (
    download_checkpoint,
    list_checkpoint_versions,
    DEFAULT_MODEL_VERSION,
)

__version__ = "0.2.0"

__all__ = [
    "process_subject",
    "OfflineConfig",
    "download_checkpoint",
    "list_checkpoint_versions",
    "DEFAULT_MODEL_VERSION",
]
