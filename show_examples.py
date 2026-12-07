"""Show retrieval / RAG examples for PathVQA test images.

Two modes:
    retrieval  Show a test image and its top-k most similar train images
               (with their Q/A). No LLM needed.
    rag        Retrieve k train images, ask MedGemma the test question, and
               print the retrieved context, ground truth and predicted answer.

Usage:
    python show_examples.py retrieval --test-idx 0 --k 5
    python show_examples.py rag --k 10                  # random test row
    python show_examples.py rag --test-idx 42 --save-dir figures
    python show_examples.py retrieval --retriever graph   # entity-graph retrieval
    python show_examples.py retrieval --index-set both    # PathVQA + ARCH indexes together
"""

import argparse
import os
import random

import matplotlib.pyplot as plt

from rag_common import (
    DEFAULT_MEDGEMMA_PATH,
    add_retriever_args,
    build_retrieve_fn,
    get_dataset,
    get_image_by_id,
    load_medgemma,
    multimodal_rag_pipeline,
    short_context,
)


def show_or_save(fig, save_dir, filename):
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        path = os.path.join(save_dir, filename)
        fig.savefig(path, bbox_inches="tight")
        print(f"Saved figure to {path}")
        plt.close(fig)
    else:
        plt.show()


def show_retrieval_example(retrieve_fn, test_idx, k, save_dir):
    ds = get_dataset()
    test_sample = ds["test"][test_idx]
    test_image = test_sample["image"]
    test_question = str(test_sample.get("question", "")).strip()
    test_answer = str(test_sample.get("answer", test_sample.get("answers", ""))).strip()

    print(f"Test sample index: {test_idx}")
    print(f"Question: {test_question}")
    print(f"Ground-truth answer: {test_answer}")

    # Use the test image as query for image-to-image retrieval
    retrieved_docs = retrieve_fn(test_image, k)

    # Show query image
    fig = plt.figure(figsize=(4, 4))
    plt.imshow(test_image)
    plt.axis("off")
    plt.title("Query image (from test split)")
    show_or_save(fig, save_dir, f"test_{test_idx}_query.png")

    # Show retrieved similar images
    image_results = [doc for doc in retrieved_docs if doc.metadata.get("type") == "image"]
    if not image_results:
        print("No image documents were retrieved.")
        return

    cols = min(3, len(image_results))
    rows = (len(image_results) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False)
    axes = axes.flatten()

    for idx, doc in enumerate(image_results):
        ax = axes[idx]
        image_id = doc.metadata.get("image_id")
        try:
            ax.imshow(get_image_by_id(image_id))
        except Exception:
            ax.text(0.5, 0.5, "Image not found", ha="center", va="center")
        ax.axis("off")
        title = f"Top {idx + 1} [{doc.metadata.get('source', '')}]"
        if "fgw_distance" in doc.metadata:
            title += f" (FGW {doc.metadata['fgw_distance']:.3f})"
        ax.set_title(f"{title}\n{short_context(doc.metadata)}", fontsize=9)

    for j in range(len(image_results), len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    show_or_save(fig, save_dir, f"test_{test_idx}_retrieved.png")

    for doc in retrieved_docs:
        print(f"  - {doc.metadata['image_id']} | {short_context(doc.metadata, 200).replace(chr(10), ' | ')}")


def show_rag_example(retrieve_fn, pipe, test_idx, k, save_dir):
    ds = get_dataset()
    test_row = ds["test"][test_idx]

    predicted_answer, retrieved_docs = multimodal_rag_pipeline(
        pipe, retrieve_fn, test_row["image"], test_row["question"], k=k
    )

    fig = plt.figure(figsize=(4, 4))
    plt.imshow(test_row["image"])
    plt.axis("off")
    plt.title(f"Test image {test_idx}")
    show_or_save(fig, save_dir, f"test_{test_idx}_rag.png")

    print(f"Retrieved {len(retrieved_docs)} images:")
    for doc in retrieved_docs:
        print(f"  - {doc.metadata['image_id']} | {short_context(doc.metadata, 200).replace(chr(10), ' | ')}")

    print(f"\nQuestion: {test_row['question']}")
    print(f"Ground-truth answer: {test_row['answer']}")
    print(f"MedGemma answer: {predicted_answer}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["retrieval", "rag"])
    parser.add_argument("--test-idx", type=int, default=None,
                        help="Test split row to use (default: 0 for retrieval, random for rag).")
    parser.add_argument("--k", type=int, default=None,
                        help="Number of train images to retrieve (default: 5 for retrieval, 10 for rag).")
    add_retriever_args(parser)
    parser.add_argument("--medgemma-path", default=DEFAULT_MEDGEMMA_PATH)
    parser.add_argument("--save-dir", default=None,
                        help="Save figures here instead of opening a window.")
    args = parser.parse_args()

    retrieve_fn = build_retrieve_fn(args)
    n_test = len(get_dataset()["test"])

    if args.mode == "retrieval":
        test_idx = args.test_idx if args.test_idx is not None else 0
        show_retrieval_example(retrieve_fn, test_idx, args.k or 5, args.save_dir)
    else:
        test_idx = args.test_idx if args.test_idx is not None else random.randrange(n_test)
        pipe = load_medgemma(args.medgemma_path)
        show_rag_example(retrieve_fn, pipe, test_idx, args.k or 10, args.save_dir)


if __name__ == "__main__":
    main()
