from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("INSPECTION_DATA", ROOT / "data"))
ARTIFACTS = Path(os.environ.get("INSPECTION_ARTIFACTS", ROOT / "artifacts"))
CATEGORIES = ("can", "fabric", "walnuts")
REVISION = "9a6d209dc83082a4ab0761c4792de957f56b053f"
DATASET = "pjramg/MVTecAD2_FO"
SIZE = 320
SEED = 42
