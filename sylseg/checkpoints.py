"""Version-aware pretrained checkpoint management for SylSeg."""

import re
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import EntryNotFoundError


REPO_ID = "vahidashkanichenarlog/segmentation"

DEFAULT_MODEL_VERSION = "20260701"

DEFAULT_CHECKPOINT = (
    f"{DEFAULT_MODEL_VERSION}/"
    f"best_syl_{DEFAULT_MODEL_VERSION}.pth"
)


def list_checkpoint_versions():
    """List available checkpoint versions on Hugging Face."""

    api = HfApi()

    files = api.list_repo_files(
        repo_id=REPO_ID,
        repo_type="model",
        revision="main",
    )

    versions = set()

    for filename in files:
        match = re.fullmatch(
            r"(\d{8})/best_syl_\1\.pth",
            filename,
        )

        if match:
            versions.add(match.group(1))

    return sorted(versions, reverse=True)


def download_checkpoint(
    cache_dir=None,
    local_files_only=False,
    *,
    version=None,
):
    """Download or retrieve a specific SylSeg checkpoint."""

    if version is None:
        version = DEFAULT_MODEL_VERSION

    version = str(version).strip()

    if version == "latest":
        if local_files_only:
            raise ValueError(
                "Specify an exact model version "
                "when using local_files_only=True."
            )

        versions = list_checkpoint_versions()

        if not versions:
            raise RuntimeError(
                "No SylSeg checkpoints were found."
            )

        version = versions[0]

    if not re.fullmatch(r"\d{8}", version):
        raise ValueError(
            "Model version must use YYYYMMDD format "
            "or be 'latest'."
        )

    filename = f"{version}/best_syl_{version}.pth"

    try:
        return hf_hub_download(
            repo_id=REPO_ID,
            filename=filename,
            repo_type="model",
            revision="main",
            cache_dir=cache_dir,
            local_files_only=local_files_only,
        )

    except EntryNotFoundError as exc:
        if local_files_only:
            raise FileNotFoundError(
                f"Checkpoint version {version} "
                "is not available in the local cache."
            ) from exc

        raise FileNotFoundError(
            f"SylSeg checkpoint version {version} "
            "could not be found on Hugging Face."
        ) from exc
