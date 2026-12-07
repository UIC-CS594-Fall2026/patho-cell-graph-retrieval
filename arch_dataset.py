"""ARCH dataset (Gamper & Rajpoot, CVPR 2021): histopathology images with captions.

Layout after download_arch.py:
    <arch_dir>/books_set/captions.json   {"0": {"figure_id", "letter", "caption", "uuid"}, ...}
    <arch_dir>/books_set/images/<uuid>.png
    <arch_dir>/pubmed_set/captions.json  {"0": {"caption", "uuid"}, ...}
    <arch_dir>/pubmed_set/images/<uuid>.jpg|png

Image ids used in the indexes: arch_books_<uuid> and arch_pubmed_<uuid>.

License: CC BY-NC-SA 4.0, research use only. Cite the paper if you publish with it.
"""

import json
import os

from PIL import Image

ARCH_BASE_URL = "https://warwick.ac.uk/fac/cross_fac/tia/data/arch"
ARCH_SUBSETS = ("books", "pubmed")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")

_arch_dir = os.environ.get("ARCH_DIR", "data/arch")


def set_arch_dir(path):
    global _arch_dir
    if path:
        _arch_dir = path


def get_arch_dir():
    return _arch_dir


def _image_path(subset, uuid, arch_dir=None):
    folder = os.path.join(arch_dir or _arch_dir, f"{subset}_set", "images")
    for ext in IMAGE_EXTENSIONS:
        path = os.path.join(folder, uuid + ext)
        if os.path.exists(path):
            return path
    return None


def _removed_path(subset, uuid, arch_dir):
    folder = os.path.join(arch_dir, f"{subset}_set", "images", "removed_duplicates")
    return any(os.path.exists(os.path.join(folder, uuid + ext)) for ext in IMAGE_EXTENSIONS)


def load_arch_records(subsets=ARCH_SUBSETS, arch_dir=None):
    """One record per image (de-duplicated by uuid); captions whose image is missing are skipped."""
    arch_dir = arch_dir or _arch_dir
    records, seen, missing, removed = [], set(), 0, 0
    for subset in subsets:
        captions_path = os.path.join(arch_dir, f"{subset}_set", "captions.json")
        if not os.path.exists(captions_path):
            raise FileNotFoundError(f"{captions_path} not found. Run download_arch.py first.")
        with open(captions_path) as f:
            captions = json.load(f)

        for key in sorted(captions, key=int):
            entry = captions[key]
            uuid = entry["uuid"]
            image_id = f"arch_{subset}_{uuid}"
            if image_id in seen:
                continue
            if _image_path(subset, uuid, arch_dir) is None:
                if _removed_path(subset, uuid, arch_dir):
                    removed += 1
                else:
                    missing += 1
                continue
            seen.add(image_id)
            records.append({
                "source": "arch",
                "subset": subset,
                "type": "image",
                "image_id": image_id,
                "uuid": uuid,
                "caption": " ".join(str(entry.get("caption", "")).split()),
                "figure_id": entry.get("figure_id"),
                "letter": entry.get("letter"),
            })
    if missing:
        print(f"ARCH: skipped {missing} captions whose image file is missing")
    if removed:
        print(f"ARCH: skipped {removed} images removed as PathVQA duplicates (dedup_arch.py)")
    return records


def get_arch_image_by_id(image_id):
    """Load an ARCH image from an id like 'arch_books_<uuid>'."""
    _, subset, uuid = image_id.split("_", 2)
    path = _image_path(subset, uuid)
    if path is None:
        raise FileNotFoundError(f"No image for {image_id} under {_arch_dir}. Set --arch-dir or ARCH_DIR.")
    return Image.open(path).convert("RGB")
