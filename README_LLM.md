# Notebook → Scripts Refactor (LLM-assisted)

The code in `multimodalRAGbaseline.ipynb` was split into standalone scripts with the help of Claude (Claude Code). The embedding, retrieval, prompt and scoring logic is the same as in the notebook; only the structure changed.

## Files

| File | Notebook cells | What it does |
|---|---|---|
| [rag_common.py](rag_common.py) | 3, 4, 6, 12, 13, 18, 22 | Shared code the other three import: the CLIP model and embedding functions, dataset loading, looking up train images by ID, loading the FAISS index, retrieval, and the MedGemma prompt and RAG pipeline. |
| [build_index.py](build_index.py) | 8, 9, 11 | Embeds the train images with CLIP and saves the FAISS index to `faiss_pathvqa_index_baseline/`. |
| [show_examples.py](show_examples.py) | 14, 23 | `retrieval` mode shows a test image and its top-k similar train images. `rag` mode runs MedGemma and prints the retrieved Q/A, the ground truth and the predicted answer. |
| [evaluate.py](evaluate.py) | 25 | Exact-match accuracy on a subset of the test split. |
| [requirements.txt](requirements.txt) | 0, 1 | Libraries from the notebook. `transformers==5.23.0` and `tokenizers==0.23.1` are pinned as in the notebook. `torch`, `pillow`, `numpy` and `tqdm` were added because the code imports them. Packages the scripts don't use (pymupdf, langgraph, etc.) are listed separately at the bottom. |

## Usage

```bash
pip install -r requirements.txt
python build_index.py                      # --max-samples N for a quick subset
python show_examples.py retrieval --test-idx 0 --k 5
python show_examples.py rag --k 10         # random test row
python evaluate.py --subset-size 50 --k 10 --output results/eval_k10.json
```

## Changes from the notebook

- **Not rebuilding the index:** `build_index.py` won't overwrite an index that already exists unless you pass `--overwrite`. The existing `faiss_pathvqa_index_baseline/` keeps being used as it is.
- **Settings as arguments:** subset size, k, the index path and the MedGemma path (default `../google/medgemma-4b-it`) are command-line arguments instead of fixed values.
- **Saving figures:** `show_examples.py` takes `--save-dir`, which saves the figures to files instead of opening a window. That helps on a GPU server with no display.
- **Saving evaluation results:** `evaluate.py` can write each test case's result, including the retrieved image IDs, to a JSON file.
- **Unchanged logic:** embedding, retrieval, the prompt and the scoring are all the same as in the notebook.
- **Left out:** the PDF-processing cells, the Hugging Face login and download cells, the candy test, and the unused `create_multimodal_message` function.
