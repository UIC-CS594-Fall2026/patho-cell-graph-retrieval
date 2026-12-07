"""Build entity graphs for the PathVQA train images and store their fingerprints in FAISS.

The train split has one row per question, and many rows share the same image, so
images are de-duplicated (by content hash) and each unique image gets one graph.
Every Q/A pair of that image is kept in the FAISS metadata.

SAM 2 is slow, so graphs are checkpointed to <index>/graphs.pkl as they are
built. Re-running the script resumes where it stopped.

--dataset arch indexes the ARCH images instead (run download_arch.py first),
one entry per image with its caption, into faiss_arch_graph_index/. Use the same
graph settings for both indexes so they can be searched together.

Usage:
    python build_graph_index.py                      # all unique train images
    python build_graph_index.py --dataset arch       # ARCH books + PubMed images
    python build_graph_index.py --max-images 200     # quick subset
    python build_graph_index.py --points-per-side 16 # faster, fewer small objects
    python build_graph_index.py --points-per-batch 16 # less GPU/CPU memory, same masks
"""

import argparse
import hashlib
import os
import shutil

from datasets import Image as HFImage
from langchain_community.vectorstores import FAISS
from tqdm.auto import tqdm

from graph_common import (
    DEFAULT_GRAPH_INDEX_PATH,
    GraphConfig,
    get_device,
    graph_fingerprint,
    image_to_graph,
    load_graphs,
    precomputed_embeddings,
    save_graphs,
)
from arch_dataset import ARCH_SUBSETS, load_arch_records, set_arch_dir
from rag_common import ARCH_GRAPH_INDEX_PATH, get_dataset, get_image_by_id


def group_train_images(train_split):
    """Return unique images in order of first appearance, each with all its Q/A rows."""
    raw = train_split.cast_column("image", HFImage(decode=False))
    groups = {}
    for i, row in enumerate(tqdm(raw, desc="Grouping train rows by image", unit="row")):
        image = row["image"]
        image_bytes = image["bytes"]
        if image_bytes is None:
            with open(image["path"], "rb") as f:
                image_bytes = f.read()
        key = hashlib.md5(image_bytes).hexdigest()

        if key not in groups:
            groups[key] = {"source": "path-vqa", "split": "train", "type": "image",
                           "image_id": f"train_{i}", "rows": [], "qa_pairs": []}
        groups[key]["rows"].append(i)
        groups[key]["qa_pairs"].append({
            "question": str(row.get("question", "")).strip(),
            "answer": str(row.get("answer", "")).strip(),
        })

    items = list(groups.values())
    for item in items:
        # First Q/A for compatibility with the CLIP baseline; all of them in qa_pairs
        item["question"] = item["qa_pairs"][0]["question"]
        item["answer"] = item["qa_pairs"][0]["answer"]
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["pathvqa", "arch"], default="pathvqa")
    parser.add_argument("--index-path", default=None,
                        help=f"Default: {DEFAULT_GRAPH_INDEX_PATH} (pathvqa) or {ARCH_GRAPH_INDEX_PATH} (arch).")
    parser.add_argument("--arch-dir", default=None, help="Where download_arch.py put ARCH (default: data/arch).")
    parser.add_argument("--arch-subsets", nargs="+", choices=ARCH_SUBSETS, default=list(ARCH_SUBSETS))
    parser.add_argument("--max-images", type=int, default=None,
                        help="Only process the first N unique images (default: all).")
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--overwrite", action="store_true",
                        help="Delete the existing index and graphs and start from scratch.")
    defaults = GraphConfig()
    parser.add_argument("--sam-model-id", default=defaults.sam_model_id)
    parser.add_argument("--dino-model-id", default=defaults.dino_model_id)
    parser.add_argument("--points-per-side", type=int, default=defaults.points_per_side)
    parser.add_argument("--max-nodes", type=int, default=defaults.max_nodes)
    parser.add_argument("--max-side", type=int, default=defaults.max_side)
    parser.add_argument("--points-per-batch", type=int, default=defaults.points_per_batch,
                        help="SAM 2 prompts decoded at once; lower it if memory runs out.")
    parser.add_argument("--allow-cpu", action="store_true",
                        help="Run even without a GPU (very slow, needs a lot of RAM).")
    args = parser.parse_args()
    if args.index_path is None:
        args.index_path = DEFAULT_GRAPH_INDEX_PATH if args.dataset == "pathvqa" else ARCH_GRAPH_INDEX_PATH
    set_arch_dir(args.arch_dir)

    device = get_device()
    print(f"Device: {device}")
    if device == "cpu" and not args.allow_cpu:
        raise SystemExit(
            "No GPU found, so SAM 2 would run on the CPU, which is extremely slow and can run out of "
            "memory.\nCheck the GPU with `nvidia-smi` and "
            "`python -c \"import torch; print(torch.cuda.is_available())\"`, "
            "or pass --allow-cpu to run anyway."
        )

    if args.overwrite and os.path.isdir(args.index_path):
        shutil.rmtree(args.index_path)
    os.makedirs(args.index_path, exist_ok=True)

    cfg = GraphConfig(
        sam_model_id=args.sam_model_id,
        dino_model_id=args.dino_model_id,
        points_per_side=args.points_per_side,
        max_nodes=args.max_nodes,
        max_side=args.max_side,
        points_per_batch=args.points_per_batch,
    )
    if os.path.exists(os.path.join(args.index_path, "graph_config.json")):
        saved = GraphConfig.load(args.index_path)
        if saved != cfg:
            raise SystemExit(
                f"{args.index_path} was built with different settings:\n  {saved}\n"
                "Use the same settings to resume, or pass --overwrite to rebuild."
            )
    cfg.save(args.index_path)

    if args.dataset == "pathvqa":
        items = group_train_images(get_dataset()["train"])
        print(f"{len(items)} unique images in the PathVQA train split")
    else:
        items = load_arch_records(args.arch_subsets)
        print(f"{len(items)} ARCH images ({', '.join(args.arch_subsets)})")
    if args.max_images is not None:
        items = items[:args.max_images]

    graphs = load_graphs(args.index_path)
    todo = [item for item in items if item["image_id"] not in graphs]
    print(f"{len(graphs)} graphs already built, {len(todo)} to go")

    for n_done, item in enumerate(tqdm(todo, desc="SAM 2 + DINOv3 graphs", unit="image"), start=1):
        try:
            image = get_image_by_id(item["image_id"])
            graphs[item["image_id"]] = image_to_graph(image, cfg)
        except Exception as e:
            print(f"Error building graph for {item['image_id']}: {e}")
        if n_done % args.checkpoint_every == 0:
            save_graphs(graphs, args.index_path)
    save_graphs(graphs, args.index_path)

    # Fingerprints -> FAISS (one entry per unique image)
    text_embeddings, metadatas = [], []
    for item in items:
        graph = graphs.get(item["image_id"])
        if graph is None:
            continue
        text_embeddings.append((f"[Graph: {item['image_id']}]", graph_fingerprint(graph, cfg)))
        metadatas.append({
            **item,
            "num_nodes": int(len(graph["centroids"])),
            "num_edges": int(len(graph["edges"])),
        })

    vector_store = FAISS.from_embeddings(
        text_embeddings=text_embeddings,
        embedding=precomputed_embeddings(),
        metadatas=metadatas,
    )
    vector_store.save_local(args.index_path)
    print(f"Saved {len(metadatas)} graph fingerprints to {args.index_path}")


if __name__ == "__main__":
    main()
