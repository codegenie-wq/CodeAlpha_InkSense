"""Local opt-in application input collection, separate from recognition history."""
import os
from pathlib import Path
from uuid import uuid4

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("development", "heldout")


def sample_root():
    return Path(os.environ.get("INKSENSE_SAMPLE_DIR", ROOT / "runtime/studio-samples"))


def save_sample(image: Image.Image, symbol: str, split: str):
    # Codepoint folders keep uppercase and lowercase separate on Windows.
    folder = sample_root() / split / f"u{ord(symbol):04x}"
    folder.mkdir(parents=True, exist_ok=True)
    sample_id = uuid4().hex
    pending = folder / (sample_id + ".tmp")
    try:
        image.save(pending, "PNG")
        pending.replace(folder / (sample_id + ".png"))
    finally:
        pending.unlink(missing_ok=True)
    return sample_id


def sample_counts():
    return {split: sum(1 for _ in (sample_root() / split).glob("u*/*.png")) for split in SPLITS}

