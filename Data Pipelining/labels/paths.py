"""
Filesystem anchors for the data-pipeline packages.

>>> PATHS RESOLVE FROM __file__, NEVER FROM THE WORKING DIRECTORY <<<
    Every module used to hardcode Path("data"), which only resolved
    correctly when the process happened to start in the pipeline root. That
    broke the moment the project was reorganised into "Data Pipelining/" and
    "Model/" as sibling trees. Anchoring on __file__ means a module can be
    run, imported, or scheduled from anywhere and still find the same files.

Layout this assumes:

    Research Project/
    |-- Data Pipelining/        <- PIPELINE_ROOT
    |   |-- data/               <- DATA_DIR  (the one and only data directory)
    |   |-- dataCollection/     (was sources/)
    |   |-- features/
    |   +-- labels/
    +-- Model/
        +-- model/              reads DATA_DIR, writes its own artifacts/

This file is duplicated verbatim in dataCollection/, features/ and labels/.
That is deliberate: a shared module would have to be imported across package
boundaries or placed on sys.path, and both reintroduce exactly the
working-directory dependence this exists to remove.
"""

from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = PACKAGE_DIR.parent
DATA_DIR = PIPELINE_ROOT / "data"


def data_path(*parts: str) -> Path:
    """DATA_DIR / parts — the only way modules should build a data path."""
    return DATA_DIR.joinpath(*parts)
