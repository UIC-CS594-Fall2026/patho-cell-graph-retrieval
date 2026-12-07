"""Download and extract the ARCH dataset.

    books_set.zip   ~5.3 GB  (4,305 captions / 4,270 images, from pathology textbooks)
    pubmed_set.zip  ~0.5 GB  (3,309 captions / 3,309 images, from PubMed articles)

Downloads resume if interrupted (re-run the same command). macOS metadata
(__MACOSX/, .DS_Store) in the zips is skipped. Extraction needs roughly the zip
size again in free space; the zips are deleted afterwards unless --keep-zip.

License: CC BY-NC-SA 4.0, research use only. If you publish work using ARCH, cite:
    Gamper & Rajpoot, "Multiple Instance Captioning: Learning Representations from
    Histopathology Textbooks and Articles", CVPR 2021.

Usage:
    python download_arch.py                       # both subsets into data/arch
    python download_arch.py --subsets pubmed      # just the smaller one
    python download_arch.py --arch-dir /data/arch
"""

import argparse
import os
import ssl
import urllib.request
import zipfile

from tqdm.auto import tqdm

from arch_dataset import ARCH_BASE_URL, ARCH_SUBSETS, get_arch_dir, load_arch_records


def _ssl_context():
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def download(url, dest):
    """Stream url to dest, resuming from a partial file."""
    ctx = _ssl_context()
    head = urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), context=ctx)
    total = int(head.headers["Content-Length"])

    done = os.path.getsize(dest) if os.path.exists(dest) else 0
    if done == total:
        print(f"{dest} already downloaded")
        return
    if done > total:
        os.remove(dest)
        done = 0

    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, context=ctx) as response, open(dest, "ab" if done else "wb") as f, \
            tqdm(total=total, initial=done, unit="B", unit_scale=True, desc=os.path.basename(dest)) as bar:
        if done and response.status != 206:  # server ignored the range: start over
            f.seek(0)
            f.truncate()
            bar.reset()
        while chunk := response.read(1 << 20):
            f.write(chunk)
            bar.update(len(chunk))

    if os.path.getsize(dest) != total:
        raise RuntimeError(f"{dest} is incomplete; re-run to resume")


def extract(zip_path, arch_dir):
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist()
                   if not m.filename.startswith("__MACOSX") and not m.filename.endswith(".DS_Store")]
        for member in tqdm(members, desc=f"Extracting {os.path.basename(zip_path)}", unit="file"):
            z.extract(member, arch_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arch-dir", default=get_arch_dir())
    parser.add_argument("--subsets", nargs="+", choices=ARCH_SUBSETS, default=list(ARCH_SUBSETS))
    parser.add_argument("--keep-zip", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.arch_dir, exist_ok=True)
    for subset in args.subsets:
        name = f"{subset}_set"
        if os.path.exists(os.path.join(args.arch_dir, name, "captions.json")):
            print(f"{name} already extracted in {args.arch_dir}")
            continue
        zip_path = os.path.join(args.arch_dir, f"{name}.zip")
        download(f"{ARCH_BASE_URL}/{name}.zip", zip_path)
        extract(zip_path, args.arch_dir)
        if not args.keep_zip:
            os.remove(zip_path)

    records = load_arch_records(args.subsets, args.arch_dir)
    for subset in args.subsets:
        print(f"{subset}: {sum(r['subset'] == subset for r in records)} images with captions")


if __name__ == "__main__":
    main()
