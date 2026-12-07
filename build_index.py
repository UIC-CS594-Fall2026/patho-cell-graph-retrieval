"""Embed images with CLIP and store them in a FAISS vector store.

--dataset pathvqa (default): PathVQA train split, one entry per question row
    -> faiss_pathvqa_index_baseline/
--dataset arch: ARCH books + PubMed images (run download_arch.py first), one entry
    per image with its caption -> faiss_arch_clip_index/

Usage:
    python build_index.py                       # full PathVQA train split
    python build_index.py --max-samples 500     # quick subset
    python build_index.py --overwrite           # rebuild an existing index
    python build_index.py --dataset arch        # ARCH (both subsets)
"""

import argparse
import hashlib
import os
import shutil

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm.auto import tqdm

from arch_dataset import ARCH_SUBSETS, get_arch_image_by_id, load_arch_records, set_arch_dir
from rag_common import (
    ARCH_VECTOR_STORE_PATH,
    CLIP_BATCH_SIZE,
    DEFAULT_VECTOR_STORE_PATH,
    embed_images,
    embedding_model,
    get_dataset,
    to_rgb,
)


def embed_batch(keys, images, batch_size):
    """Embed one batch; if the batch fails, retry image by image so one bad image is skipped."""
    try:
        return dict(zip(keys, embed_images(images, batch_size)))
    except Exception as e:
        print(f"Batch failed ({e}); retrying one at a time")
        out = {}
        for key, image in zip(keys, images):
            try:
                out[key] = embed_images([image])[0]
            except Exception as e:
                print(f"Error embedding {key}: {e}")
        return out


def build_docs_and_embeddings(train_ds, batch_size=CLIP_BATCH_SIZE):
    """One entry per train row (as in the notebook). Rows that share an image reuse its embedding."""
    rows = []  # (row index, image key, question, answer)
    embeddings = {}  # image key -> embedding
    pending_keys, pending_images = [], []

    for i, sample in enumerate(tqdm(train_ds, desc="Building multimodal docs", unit="sample")):
        try:
            pil_image = to_rgb(sample["image"])

            question = str(sample.get("question", "")).strip()
            answer_value = sample.get("answer", sample.get("answers", ""))
            if isinstance(answer_value, (list, tuple)):
                answer = " | ".join(str(a) for a in answer_value)
            else:
                answer = str(answer_value).strip()

            key = hashlib.md5(pil_image.tobytes() + str(pil_image.size).encode()).hexdigest()
            if key not in embeddings and key not in pending_keys:
                pending_keys.append(key)
                pending_images.append(pil_image)
            rows.append((i, key, question, answer))
        except Exception as e:
            print(f"Error processing train sample {i}: {e}")
            continue

        if len(pending_images) >= batch_size:
            embeddings.update(embed_batch(pending_keys, pending_images, batch_size))
            pending_keys, pending_images = [], []
    embeddings.update(embed_batch(pending_keys, pending_images, batch_size))
    print(f"Embedded {len(embeddings)} unique images for {len(rows)} rows")

    all_docs, all_embeddings = [], []
    for i, key, question, answer in rows:
        if key not in embeddings:
            continue
        all_embeddings.append(embeddings[key])
        all_docs.append(Document(
            page_content=f"[Image: train_{i}]",
            metadata={
                "source": "path-vqa",
                "split": "train",
                "index": i,
                "type": "image",
                "image_id": f"train_{i}",
                "question": question,
                "answer": answer,
            },
        ))
    return all_docs, np.array(all_embeddings)


def build_arch_docs_and_embeddings(records, batch_size=CLIP_BATCH_SIZE):
    all_docs = []
    all_embeddings = []
    for start in tqdm(range(0, len(records), batch_size), desc="Embedding ARCH images", unit="batch"):
        batch, images = [], []
        for record in records[start:start + batch_size]:
            try:
                images.append(get_arch_image_by_id(record["image_id"]))
                batch.append(record)
            except Exception as e:
                print(f"Error loading {record['image_id']}: {e}")
        embedded = embed_batch([r["image_id"] for r in batch], images, batch_size)
        for record in batch:
            if record["image_id"] in embedded:
                all_embeddings.append(embedded[record["image_id"]])
                all_docs.append(Document(page_content=f"[Image: {record['image_id']}]", metadata=record))
    return all_docs, np.array(all_embeddings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["pathvqa", "arch"], default="pathvqa")
    parser.add_argument("--vector-store-path", default=None,
                        help=f"Default: {DEFAULT_VECTOR_STORE_PATH} (pathvqa) or {ARCH_VECTOR_STORE_PATH} (arch).")
    parser.add_argument("--arch-dir", default=None, help="Where download_arch.py put ARCH (default: data/arch).")
    parser.add_argument("--arch-subsets", nargs="+", choices=ARCH_SUBSETS, default=list(ARCH_SUBSETS))
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Only embed the first N samples (default: all).")
    parser.add_argument("--batch-size", type=int, default=CLIP_BATCH_SIZE,
                        help="Images per CLIP batch; lower it if GPU memory runs out.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete and rebuild the vector store if it already exists.")
    args = parser.parse_args()
    if args.vector_store_path is None:
        args.vector_store_path = DEFAULT_VECTOR_STORE_PATH if args.dataset == "pathvqa" else ARCH_VECTOR_STORE_PATH
    set_arch_dir(args.arch_dir)

    if os.path.isdir(args.vector_store_path):
        if not args.overwrite:
            print(f"Vector store already exists at {args.vector_store_path}. "
                  "Pass --overwrite to rebuild it.")
            return
        shutil.rmtree(args.vector_store_path)

    if args.dataset == "pathvqa":
        train_ds = get_dataset()["train"]
        if args.max_samples is not None:
            train_ds = train_ds.select(range(min(args.max_samples, len(train_ds))))
        all_docs, embeddings_array = build_docs_and_embeddings(train_ds, args.batch_size)
    else:
        records = load_arch_records(args.arch_subsets)[:args.max_samples]
        all_docs, embeddings_array = build_arch_docs_and_embeddings(records, args.batch_size)
    print(f"Embedded {len(all_docs)} docs, embeddings shape {embeddings_array.shape}")

    print("Building vector store...")
    text_embeddings = [(doc.page_content, emb) for doc, emb in zip(all_docs, embeddings_array)]
    metadatas = [doc.metadata for doc in all_docs]

    vector_store = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=embedding_model,
        metadatas=metadatas,
    )
    vector_store.save_local(args.vector_store_path)
    print(f"Saved vector store to {args.vector_store_path}")


if __name__ == "__main__":
    main()
