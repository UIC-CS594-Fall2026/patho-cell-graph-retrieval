"""Evaluate the multimodal RAG baseline on the PathVQA test split (exact match).

Usage:
    python evaluate.py --subset-size 50 --k 10
    python evaluate.py --subset-size 200 --output results/eval_k10.json
    python evaluate.py --retriever graph --k 5 --output results/eval_graph_k5.json
    python evaluate.py --retriever clip_graph --k 5 --output results/eval_clip_graph_k5.json
    python evaluate.py --retriever graph --index-set both --k 5   # PathVQA + ARCH indexes
"""

import argparse
import json
import os

from tqdm.auto import tqdm

from rag_common import (
    DEFAULT_MEDGEMMA_PATH,
    add_retriever_args,
    build_retrieve_fn,
    get_dataset,
    load_medgemma,
    multimodal_rag_pipeline,
)


def normalize_answer(text):
    return " ".join(str(text).lower().strip().replace(".", "").split())


def evaluate(pipe, retrieve_fn, subset_size, k):
    test_split = get_dataset()["test"]
    results = []

    for test_idx in tqdm(range(min(subset_size, len(test_split))), desc="Testing subset", unit="case"):
        test_row = test_split[test_idx]
        predicted_answer, retrieved_docs = multimodal_rag_pipeline(
            pipe, retrieve_fn, test_row["image"], test_row["question"], k=k
        )

        ground_truth = str(test_row.get("answer", test_row.get("answers", ""))).strip()
        predicted_answer = str(predicted_answer).strip()

        is_correct = normalize_answer(predicted_answer) == normalize_answer(ground_truth)

        results.append({
            "test_idx": test_idx,
            "question": test_row["question"],
            "ground_truth": ground_truth,
            "predicted_answer": predicted_answer,
            "correct": is_correct,
            "retrieved_ids": [doc.metadata.get("image_id") for doc in retrieved_docs],
        })

    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset-size", type=int, default=50)
    parser.add_argument("--k", type=int, default=10)
    add_retriever_args(parser)
    parser.add_argument("--medgemma-path", default=DEFAULT_MEDGEMMA_PATH)
    parser.add_argument("--output", default=None, help="Optional JSON file to write per-case results to.")
    args = parser.parse_args()

    retrieve_fn = build_retrieve_fn(args)
    pipe = load_medgemma(args.medgemma_path)

    results = evaluate(pipe, retrieve_fn, args.subset_size, args.k)

    exact_match_accuracy = sum(r["correct"] for r in results) / len(results)
    print(f"Subset size: {len(results)}")
    print(f"Exact-match accuracy: {exact_match_accuracy:.2%}")

    for r in results:
        status = "PASS" if r["correct"] else "MISS"
        print(f"[{status}] Test {r['test_idx']} | Q: {r['question']}")
        print(f"  Predicted: {r['predicted_answer']}")
        print(f"  Ground truth: {r['ground_truth']}")

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w") as f:
            json.dump({
                "subset_size": len(results),
                "k": args.k,
                "retriever": args.retriever,
                "clip_indexes": args.vector_store_path if args.retriever != "graph" else None,
                "graph_indexes": args.graph_index_path if args.retriever != "clip" else None,
                "shortlist": args.shortlist if args.retriever != "clip" else None,
                "alpha": args.alpha if args.retriever != "clip" else None,
                "exact_match_accuracy": exact_match_accuracy,
                "results": results,
            }, f, indent=2)
        print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
