"""Remove ARCH images that duplicate PathVQA test images (run after download_arch.py).

PathVQA and ARCH both draw on pathology textbooks, so the same figure can be in
both. Retrieving a test image's own copy (and its caption) from ARCH would leak the
answer. An ARCH image is flagged when, against the same PathVQA test image:
  - its 64-bit perceptual hash differs in <= --phash-max bits (default 8: the same
    picture, resized or re-encoded), or
  - its hash differs in <= --crop-phash-max bits (default 14) AND its CLIP cosine is
    >= --clip-min (default 0.95): light crops / edits of the same picture.

CLIP is never used on its own: with CLIP ViT-B/32, unrelated H&E images often score
0.95-0.98 cosine, while true duplicates can score as low as ~0.89. These defaults
were calibrated on the 858 distinct PathVQA test images (367,653 pairs): pHash <= 8
matched only true duplicates (the split contains 5 duplicate pairs), 10-12 bits
were already different images, and the combined rule matched only duplicates.
A resized + re-encoded copy is caught (0 bits) and so was a 90% centre crop
(10 bits, cosine 0.954); an 80% crop was not. Heavier crops are not reliably
caught, so check the borderline rows in the report.

Flagged images are moved to <arch_dir>/<subset>_set/removed_duplicates/, so they
drop out of every ARCH index built afterwards. --restore moves them back. If the
ARCH indexes already exist, refresh them afterwards:
    python build_index.py --dataset arch --overwrite
    python build_graph_index.py --dataset arch      # reuses built graphs, no SAM re-run

Outputs in <arch_dir>:
  duplicates_report.csv   flagged images plus borderline ones (pHash <= --review-phash-max),
                          with scores and whether they were flagged
  duplicates_review.png   side-by-side ARCH / PathVQA pairs, for checking thresholds

Usage:
    python dedup_arch.py --dry-run              # report only, move nothing
    python dedup_arch.py                        # move flagged images
    python dedup_arch.py --phash-max 10         # removes more (more false positives)
    python dedup_arch.py --splits test validation
    python dedup_arch.py --restore
"""

import argparse
import csv
import hashlib
import os
import shutil

import numpy as np
from datasets import Image as HFImage
from PIL import Image
from scipy.fft import dctn
from tqdm.auto import tqdm

from arch_dataset import ARCH_SUBSETS, IMAGE_EXTENSIONS, get_arch_dir, load_arch_records, set_arch_dir

REMOVED_DIR = "removed_duplicates"


def phash(image, hash_size=8, highfreq_factor=4):
    """64-bit perceptual hash: sign of the low-frequency DCT of a 32x32 grayscale image."""
    size = hash_size * highfreq_factor
    pixels = np.asarray(image.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64)
    low = dctn(pixels, norm="ortho")[:hash_size, :hash_size]
    bits = low > np.median(low)
    return np.packbits(bits.flatten())  # 8 bytes


def hamming_matrix(a, b):
    """Bit differences between every pair of packed hashes: (len(a), len(b))."""
    return np.unpackbits(a[:, None, :] ^ b[None, :, :], axis=-1).sum(-1)


def unique_test_images(splits):
    """Unique PathVQA images in the given splits: list of (split, first_row, PIL image)."""
    from rag_common import get_dataset

    ds = get_dataset()
    out, seen = [], set()
    for split in splits:
        raw = ds[split].cast_column("image", HFImage(decode=False))
        for i, row in enumerate(tqdm(raw.select_columns(["image"]), desc=f"Hashing PathVQA {split}", unit="row")):
            data = row["image"]["bytes"]
            if data is None:
                with open(row["image"]["path"], "rb") as f:
                    data = f.read()
            key = hashlib.md5(data).hexdigest()
            if key not in seen:
                seen.add(key)
                out.append((split, i))
    return out


def arch_file(record, arch_dir, removed=False):
    folder = os.path.join(arch_dir, f"{record['subset']}_set", "images")
    if removed:
        folder = os.path.join(folder, REMOVED_DIR)
    for ext in IMAGE_EXTENSIONS:
        path = os.path.join(folder, record["uuid"] + ext)
        if os.path.exists(path):
            return path
    return None


def hash_and_embed(load_fns, desc, batch_size):
    """pHash + CLIP-embed images given as zero-argument loaders, batch_size images in memory at a time."""
    from rag_common import embed_images

    hashes, embeddings = [], []
    with tqdm(total=len(load_fns), desc=desc, unit="image") as bar:
        for start in range(0, len(load_fns), batch_size):
            images = [load() for load in load_fns[start:start + batch_size]]
            hashes.extend(phash(image) for image in images)
            embeddings.append(embed_images(images, batch_size))
            bar.update(len(images))
    return np.stack(hashes), np.concatenate(embeddings)


def restore(arch_dir, subsets):
    moved = 0
    for subset in subsets:
        removed = os.path.join(arch_dir, f"{subset}_set", "images", REMOVED_DIR)
        if not os.path.isdir(removed):
            continue
        for name in os.listdir(removed):
            shutil.move(os.path.join(removed, name), os.path.join(os.path.dirname(removed), name))
            moved += 1
        os.rmdir(removed)
    print(f"Restored {moved} images. Rebuild the ARCH indexes to include them again.")


def save_review_sheet(pairs, path, max_pairs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from rag_common import get_dataset

    ds = get_dataset()
    pairs = pairs[:max_pairs]
    if not pairs:
        return
    fig, axes = plt.subplots(len(pairs), 2, figsize=(6, 3 * len(pairs)), squeeze=False)
    for (record, split, row, cos, ham, flagged), (ax_a, ax_t) in zip(pairs, axes):
        ax_a.imshow(Image.open(record["_path"]).convert("RGB"))
        ax_a.set_title(f"{'FLAGGED' if flagged else 'kept'}  ARCH {record['image_id'][:24]}", fontsize=8)
        ax_t.imshow(ds[split][row]["image"].convert("RGB"))
        ax_t.set_title(f"PathVQA {split} {row}\ncos {cos:.3f}  pHash {ham} bits", fontsize=8)
        ax_a.axis("off")
        ax_t.axis("off")
    plt.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch-dir", default=None, help="Default: $ARCH_DIR or data/arch.")
    parser.add_argument("--subsets", nargs="+", choices=ARCH_SUBSETS, default=list(ARCH_SUBSETS))
    parser.add_argument("--splits", nargs="+", default=["test"], help="PathVQA splits to protect.")
    parser.add_argument("--phash-max", type=int, default=8,
                        help="Flag if pHash differs in at most this many bits (of 64).")
    parser.add_argument("--crop-phash-max", type=int, default=14,
                        help="... or if pHash differs in at most this many bits AND CLIP cosine >= --clip-min.")
    parser.add_argument("--clip-min", type=float, default=0.95)
    parser.add_argument("--review-phash-max", type=int, default=16,
                        help="Also list (not remove) ARCH images this close by pHash in the report.")
    parser.add_argument("--max-review-pairs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64, help="Images per CLIP batch.")
    parser.add_argument("--dry-run", action="store_true", help="Write the report, move nothing.")
    parser.add_argument("--restore", action="store_true", help="Move previously removed images back.")
    args = parser.parse_args()

    set_arch_dir(args.arch_dir)
    arch_dir = get_arch_dir()
    if args.restore:
        restore(arch_dir, args.subsets)
        return

    from rag_common import get_dataset

    # PathVQA side
    ds = get_dataset()
    test_images = unique_test_images(args.splits)
    print(f"{len(test_images)} unique PathVQA images in {', '.join(args.splits)}")
    test_hash, test_emb = hash_and_embed(
        [lambda s=split, r=row: ds[s][r]["image"].convert("RGB") for split, row in test_images],
        "PathVQA pHash + CLIP", args.batch_size,
    )

    # ARCH side
    records = load_arch_records(args.subsets)
    for record in records:
        record["_path"] = arch_file(record, arch_dir)
    arch_hash, arch_emb = hash_and_embed(
        [lambda p=record["_path"]: Image.open(p).convert("RGB") for record in records],
        "ARCH pHash + CLIP", args.batch_size,
    )

    # Compare every ARCH image with every PathVQA test image
    cos = arch_emb @ test_emb.T
    ham = np.concatenate([hamming_matrix(arch_hash[i:i + 512], test_hash)
                          for i in range(0, len(arch_hash), 512)])
    by_phash = ham <= args.phash_max
    by_crop = (ham <= args.crop_phash_max) & (cos >= args.clip_min)
    pair_flagged = by_phash | by_crop  # judged per (ARCH, test) pair
    flagged = pair_flagged.any(1)

    best_ham = ham.min(1)
    print(f"Closest pHash per ARCH image: median {int(np.median(best_ham))} bits, "
          f"1st pct {int(np.percentile(best_ham, 1))} bits")
    print(f"Flagged {flagged.sum()} of {len(records)} ARCH images "
          f"({by_phash.any(1).sum()} by pHash, {(by_crop.any(1) & ~by_phash.any(1)).sum()} more by pHash + CLIP)")

    # Report (flagged + borderline), closest first. The pair shown is the flagged one, or the closest by pHash.
    rows = []
    for i in np.argsort(best_ham, kind="stable"):
        if not (flagged[i] or best_ham[i] <= args.review_phash_max):
            continue
        candidates = np.where(pair_flagged[i])[0] if flagged[i] else np.arange(ham.shape[1])
        j = candidates[np.lexsort((-cos[i, candidates], ham[i, candidates]))[0]]
        split, row = test_images[j]
        rows.append((records[i], split, row, float(cos[i, j]), int(ham[i, j]), bool(flagged[i])))

    report_path = os.path.join(arch_dir, "duplicates_report.csv")
    with open(report_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["arch_image_id", "pathvqa_split", "pathvqa_row", "clip_cosine", "phash_bits",
                         "flagged", "arch_caption"])
        for record, split, row, c, h, flagged_row in rows:
            writer.writerow([record["image_id"], split, row, f"{c:.4f}", h, flagged_row, record["caption"]])
    review_path = os.path.join(arch_dir, "duplicates_review.png")
    save_review_sheet(rows, review_path, args.max_review_pairs)
    print(f"Report: {report_path}\nReview sheet: {review_path}")

    if args.dry_run:
        print("Dry run: nothing moved.")
        return

    for i in np.where(flagged)[0]:
        src = records[i]["_path"]
        dest_dir = os.path.join(os.path.dirname(src), REMOVED_DIR)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.move(src, os.path.join(dest_dir, os.path.basename(src)))
    print(f"Moved {flagged.sum()} images to {REMOVED_DIR}/ folders (undo with --restore).")

    if os.path.isdir("faiss_arch_clip_index"):
        print("Note: refresh the ARCH CLIP index: python build_index.py --dataset arch --overwrite")
    if os.path.isdir("faiss_arch_graph_index"):
        print("Note: refresh the ARCH graph index: python build_graph_index.py --dataset arch "
              "(reuses built graphs)")


if __name__ == "__main__":
    main()
