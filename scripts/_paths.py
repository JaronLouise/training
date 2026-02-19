from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_DIR = REPO_ROOT / "local"

DEFAULT_MASTER_INDEX_PATH = LOCAL_DIR / "data" / "master_patch_index.csv"
DEFAULT_FOLD_SPLITS_PATH = LOCAL_DIR / "data" / "fold_splits.csv"
DEFAULT_OUTPUT_DIR = LOCAL_DIR / "outputs"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path

