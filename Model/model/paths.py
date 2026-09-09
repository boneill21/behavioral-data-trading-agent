"""
Filesystem anchors for the model package.

>>> PATHS RESOLVE FROM __file__, NEVER FROM THE WORKING DIRECTORY <<<
    See the same note in the pipeline packages. The model tree needs one
    extra hop: it lives in a SEPARATE top-level folder from the data, so it
    walks up to the project root and back down into the pipeline.

    Research Project/                <- PROJECT_ROOT
    |-- Data Pipelining/             <- PIPELINE_ROOT
    |   +-- data/                    <- DATA_DIR  (read-only from here)
    +-- Model/
        +-- model/                   <- PACKAGE_DIR
            +-- artifacts/           <- ARTIFACTS_DIR (written here)

The separation is intentional: the model consumes the pipeline's output and
owns nothing inside it. Nothing in this package writes to DATA_DIR.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
MODEL_ROOT = PACKAGE_DIR.parent
PROJECT_ROOT = MODEL_ROOT.parent

# The pipeline directory name is a constant rather than a search, so a rename
# fails with the explicit message below instead of silently resolving to an
# empty directory and reporting "run build_feature_matrix first".
PIPELINE_DIR_NAME = "Data Pipelining"
PIPELINE_ROOT = PROJECT_ROOT / PIPELINE_DIR_NAME
DATA_DIR = PIPELINE_ROOT / "data"
ARTIFACTS_DIR = PACKAGE_DIR / "artifacts"


def data_path(*parts: str) -> Path:
    return DATA_DIR.joinpath(*parts)


def require_data_dir() -> Path:
    """Fail loudly, and name the resolved path, if the pipeline moved."""
    if not DATA_DIR.is_dir():
        raise SystemExit(
            f"Data directory not found at {DATA_DIR}\n"
            f"  model/paths.py expects the pipeline at {PROJECT_ROOT}/{PIPELINE_DIR_NAME}/data\n"
            f"  If the pipeline folder was renamed or moved, update "
            f"PIPELINE_DIR_NAME in model/paths.py."
        )
    return DATA_DIR
