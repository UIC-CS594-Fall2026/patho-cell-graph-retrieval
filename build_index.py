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
import os
import shutil

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from tqdm.auto import tqdm

from arch_dataset import ARCH_SUBSETS, get_arch_image_by_id, load_arch_records, set_arch_dir
from rag_common import (
    ARCH_VECTOR_STORE_PATH,
    DEFAULT_VECTOR_STORE_PATH,
    embed_image,
    embedding_model,
    get_dataset,
    to_rgb,
)


def build_docs_and_embeddings(train_ds):
    all_docs = []
    all_embeddings = []

    for i, sample in enumerate(tqdm(train_ds, desc="Building multimodal docs", unit="sample")):
        try:
            pil_image = to_rgb(sample["image"])

            question = str(sample.get("question", "")).strip()
            answer_value = sample.get("answer", sample.get("answers", ""))
            if isinstance(answer_value, (list, tuple)):
                answer = " | ".join(str(a) for a in answer_value)
            else:
                answer = str(answer_value).strip()

            embedding = embed_image(pil_image)
            all_embeddings.append(embedding)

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
        except Exception as e:
            print(f"Error processing train sample {i}: {e}")
            continue

    return all_docs, np.array(all_embeddings)


def build_arch_docs_and_embeddings(records):
    all_docs = []
    all_embeddings = []
    for record in tqdm(records, desc="Embedding ARCH images", unit="image"):
        try:
            all_embeddings.append(embed_image(get_arch_image_by_id(record["image_id"])))
            all_docs.append(Document(page_content=f"[Image: {record['image_id']}]", metadata=record))
        except Exception as e:
            print(f"Error processing {record['image_id']}: {e}")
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
        all_docs, embeddings_array = build_docs_and_embeddings(train_ds)
    else:
        records = load_arch_records(args.arch_subsets)[:args.max_samples]
        all_docs, embeddings_array = build_arch_docs_and_embeddings(records)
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
