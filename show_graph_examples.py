"""Visualise entity-graph retrieval for one PathVQA test image.

Draws the query image with its SAM 2 / Delaunay graph on top, then the top-k
train images after FGW re-ranking, each with its own graph, FGW distance and
first Q/A pair.

Usage:
    python show_graph_examples.py --test-idx 0 --k 6
    python show_graph_examples.py --test-idx 0 --alpha 0.8 --save-dir figures
    python show_graph_examples.py --test-idx 0 --graph-index-path faiss_pathvqa_graph_index faiss_arch_graph_index
"""

import argparse
import os

import matplotlib.pyplot as plt

from graph_common import DEFAULT_GRAPH_INDEX_PATH, GraphRetriever
from arch_dataset import set_arch_dir
from rag_common import (
    ARCH_GRAPH_INDEX_PATH,
    get_dataset,
    get_image_by_id,
    short_context,
    to_rgb,
)


def draw_graph(ax, image, graph, title):
    w, h = image.size
    centroids = graph["centroids"] * [w, h]
    ax.imshow(image)
    for a, b in graph["edges"]:
        ax.plot(centroids[[a, b], 0], centroids[[a, b], 1], color="yellow", linewidth=0.8, alpha=0.8)
    ax.scatter(centroids[:, 0], centroids[:, 1], s=8 + 400 * graph["areas"], c="red", edgecolors="white",
               linewidths=0.5, zorder=3)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-idx", type=int, default=0)
    parser.add_argument("--k", type=int, default=6)
    parser.add_argument("--shortlist", type=int, default=50)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--graph-index-path", nargs="+", default=[DEFAULT_GRAPH_INDEX_PATH],
                        help=f"One or more graph indexes, e.g. {DEFAULT_GRAPH_INDEX_PATH} {ARCH_GRAPH_INDEX_PATH}")
    parser.add_argument("--arch-dir", default=None, help="Where download_arch.py put ARCH.")
    parser.add_argument("--save-dir", default=None, help="Save the figure here instead of opening a window.")
    args = parser.parse_args()
    set_arch_dir(args.arch_dir)

    retriever = GraphRetriever(args.graph_index_path)
    test_row = get_dataset()["test"][args.test_idx]
    test_image = to_rgb(test_row["image"])

    docs, query_graph = retriever.retrieve(
        test_image, k=args.k, shortlist=args.shortlist, alpha=args.alpha, return_query_graph=True
    )

    print(f"Test sample index: {args.test_idx}")
    print(f"Question: {test_row['question']}")
    print(f"Ground-truth answer: {test_row['answer']}")
    print(f"Query graph: {len(query_graph['centroids'])} nodes, {len(query_graph['edges'])} edges")
    for rank, doc in enumerate(docs, start=1):
        m = doc.metadata
        print(f"  {rank}. {m['image_id']} | FGW {m['fgw_distance']:.4f} | fingerprint {m['fingerprint_distance']:.4f}"
              f" | {m['num_nodes']} nodes | {short_context(m, 200).replace(chr(10), ' | ')}")

    cols = min(4, args.k + 1)
    rows = (args.k + 1 + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.4 * rows), squeeze=False)
    axes = axes.flatten()

    draw_graph(axes[0], test_image, query_graph,
               f"Query: test {args.test_idx}\nQ: {test_row['question'][:40]}\nA: {test_row['answer'][:40]}")
    for i, doc in enumerate(docs, start=1):
        m = doc.metadata
        draw_graph(axes[i], get_image_by_id(m["image_id"]), retriever.graphs[m["image_id"]],
                   f"Top {i}: {m['image_id'][:20]} (FGW {m['fgw_distance']:.3f})\n{short_context(m)}")
    for ax in axes[len(docs) + 1:]:
        ax.axis("off")
    plt.tight_layout()

    if args.save_dir:
        os.makedirs(args.save_dir, exist_ok=True)
        path = os.path.join(args.save_dir, f"graph_test_{args.test_idx}.png")
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved figure to {path}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
