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
python build_index.py                      # --max-samples N for a quick subset, --batch-size N for GPU memory
python show_examples.py retrieval --test-idx 0 --k 5
python show_examples.py rag --k 10         # random test row
python evaluate.py --subset-size 50 --k 10 --output results/eval_k10.json
```

## Changes from the notebook

- **Not rebuilding the index:** `build_index.py` won't overwrite an index that already exists unless you pass `--overwrite`. The existing `faiss_pathvqa_index_baseline/` keeps being used as it is.
- **CLIP on the GPU, in batches:** CLIP runs on CUDA (or Apple MPS) when available, `--batch-size` images at a time (default 64). `build_index.py` embeds each distinct PathVQA image once and reuses the vector for every row that shares it (19,654 rows, 2,599 images), still giving one index entry per row. The vectors match the original one-at-a-time CPU ones: a 40-row rebuild had cosine 1.0 with the existing `faiss_pathvqa_index_baseline/`, so the existing index stays valid.
- **Settings as arguments:** subset size, k, the index path and the MedGemma path (default `../google/medgemma-4b-it`) are command-line arguments instead of fixed values.
- **Saving figures:** `show_examples.py` takes `--save-dir`, which saves the figures to files instead of opening a window. That helps on a GPU server with no display.
- **Saving evaluation results:** `evaluate.py` can write each test case's result, including the retrieved image IDs, to a JSON file.
- **Unchanged logic:** embedding, retrieval, the prompt and the scoring are all the same as in the notebook.
- **Left out:** the PDF-processing cells, the Hugging Face login and download cells, the candy test, and the unused `create_multimodal_message` function.

---

# Entity-Graph Retrieval (SAM 2 + DINOv3 + Delaunay + FGW)

The retrieval design below is the project author's idea; Claude (Claude Code) wrote the code for it. The goal is to find train images whose entities are *arranged* similarly to the query image, not just images that look similar overall.

## Pipeline

| Step | What happens | Where |
|---|---|---|
| 1. Find objects | SAM 2's automatic mask generator segments the image (resized so the longest side is 512 px). Masks smaller than 0.02% or larger than 30% of the image are dropped, and the best 64 (by predicted IoU × stability) become nodes. If none survive, the whole image is one node. | `segment_objects` |
| 2. Describe objects | DINOv3 (ViT-S/16) runs once on the whole image at 448×448. Each object's feature is the average of the patch tokens inside its mask. | `describe_objects` |
| 3. Build graph | Mask centroids are connected with a Delaunay triangulation. If the centroids are all on a line, they are chained in order; any node still without an edge joins its nearest neighbour. | `delaunay_edges` |
| 4. Describe surroundings | Each node's surroundings are the mean DINOv3 feature of its graph neighbours. The node vector used for matching is `[object ; surroundings]`. | `surrounding_features`, `node_vectors` |
| 5. Fingerprint | One vector per graph, built from three parts: mean object feature (weight 0.45), mean surroundings feature (0.35), and structure statistics (0.20: histograms of node degree, edge length and object area, plus node count). The vector has unit length, so the cosine similarity of two fingerprints is the weighted sum of the cosine similarities of their three parts. | `graph_fingerprint` |
| 6. Shortlist | The fingerprints are stored in FAISS (same LangChain FAISS wrapper as the CLIP baseline). A query returns the 50 nearest fingerprints. | `GraphRetriever.retrieve` |
| 7. Re-rank | The query graph is compared with each shortlisted graph using Fused Gromov-Wasserstein (POT). The feature cost is `1 − cosine` between node vectors. The structure cost compares shortest-path distances along the Delaunay edges, each scaled to [0, 1]. `alpha` sets the balance: 0 = features only, 1 = structure only. The k smallest FGW distances are returned. | `fgw_distance` |

### Files

| File | What it does |
|---|---|
| [graph_common.py](graph_common.py) | The steps above, model loading and `GraphRetriever`. |
| [build_graph_index.py](build_graph_index.py) | Builds graphs for the PathVQA train images and stores the fingerprints in FAISS. |
| [show_graph_examples.py](show_graph_examples.py) | Draws the query graph and the top-k retrieved graphs over their images, with FGW distances. |
| [show_examples.py](show_examples.py), [evaluate.py](evaluate.py) | Now take `--retriever clip` (default, the baseline), `--retriever graph` or `--retriever clip_graph`. |

### Retriever options

| `--retriever` | Shortlist from | Final ranking | Needs |
|---|---|---|---|
| `clip` | CLIP image embedding (FAISS) | CLIP similarity | `faiss_pathvqa_index_baseline/` |
| `graph` | Graph fingerprint (FAISS) | FGW distance | `faiss_pathvqa_graph_index/` |
| `clip_graph` | CLIP image embedding (FAISS) | FGW distance | both indexes |

`clip_graph` combines the two (the author chose this design): CLIP finds images that look similar, then FGW orders them by how their entities are arranged. The CLIP index has one entry per question (about 7.6 per image), so it fetches `10 × shortlist` CLIP entries, merges entries of the same image, and re-ranks the first `--shortlist` unique images. Images missing from the graph index (e.g. after a `--max-images` build) are skipped. Each result records `candidate_rank` (its CLIP rank) and `fgw_distance`.

### Train-set handling

The PathVQA train split has 19,654 rows (one per question) but only 2,599 unique images. Images are de-duplicated by content hash, and each unique image gets one graph and one FAISS entry. Its `image_id` is `train_<first row>`, and all its Q/A pairs are stored in the `qa_pairs` metadata. When the graph retriever is used for RAG, the MedGemma prompt lists all Q/A pairs of each retrieved image (about 7.6 per image on average). That is why a smaller `k` (e.g. 5) is suggested for the graph retriever.

The index folder `faiss_pathvqa_graph_index/` contains:
- `index.faiss`, `index.pkl`: fingerprints + metadata
- `graphs.pkl`: per image, the DINOv3 object features (float16), centroids, areas and Delaunay edges. FGW needs these at query time.
- `graph_config.json`: the settings used. The retriever reads it so that query graphs are built in the same way as the index.

## Setup

```bash
pip install -r requirements.txt
```

- **SAM 2** is installed from GitHub. On a machine without CUDA, `SAM2_BUILD_CUDA=0 pip install -r requirements.txt` skips the optional CUDA extension. The SAM 2 weights (`facebook/sam2.1-hiera-small`) download from Hugging Face on first use.
- **DINOv3** weights (`facebook/dinov3-vits16-pretrain-lvd1689m`) are gated. Accept the license on the model's Hugging Face page, then put `HF_TOKEN=<your token>` in `.env`.
- A GPU is required by default: `build_graph_index.py` stops if PyTorch can't see a GPU (pass `--allow-cpu` to override). Before a long run, check the GPU with `nvidia-smi` and `python -c "import torch; print(torch.cuda.is_available())"`. SAM 2 automatic mask generation runs about 1,000 point prompts per image at the default `--points-per-side 32`, which is very slow and memory-hungry on a CPU. The device is picked automatically (CUDA → MPS → CPU).

## Running

```bash
# 1. Build the graph index (resumable: re-run the same command after an interruption)
python build_graph_index.py --max-images 50          # quick test first
python build_graph_index.py                          # all 2,599 unique train images
python build_graph_index.py --points-per-side 16 --overwrite   # faster, fewer small objects
python build_graph_index.py --points-per-batch 16              # if memory runs out (same masks, can resume)

# 2. Look at the graphs and what they retrieve
python show_graph_examples.py --test-idx 0 --k 6
python show_graph_examples.py --test-idx 0 --alpha 0.8 --save-dir figures   # weight structure more

# 3. Retrieval / RAG examples and evaluation with either retriever
python show_examples.py retrieval --retriever graph --test-idx 0 --k 5
python show_examples.py rag --retriever graph --k 5
python evaluate.py --retriever graph --k 5 --subset-size 50 --output results/eval_graph_k5.json
python evaluate.py --retriever clip  --k 5 --subset-size 50 --output results/eval_clip_k5.json
python evaluate.py --retriever clip_graph --k 5 --subset-size 50 --output results/eval_clip_graph_k5.json
```

Graph retriever options (`graph` and `clip_graph`, in `show_examples.py` and `evaluate.py`; `show_graph_examples.py` takes `--shortlist`, `--alpha` and `--graph-index-path` for the `graph` retriever):
- `--shortlist N`: how many unique images are re-ranked with FGW (default 50).
- `--alpha A`: FGW balance between node features (0) and structure (1) (default 0.5).
- `--graph-index-path`: index folder (default `faiss_pathvqa_graph_index`).

Settings fixed when the index is built (`build_graph_index.py`): `--points-per-side`, `--max-nodes`, `--max-side`, `--sam-model-id`, `--dino-model-id`. If you resume with different settings, the script refuses; pass `--overwrite` to rebuild. The remaining thresholds (mask area limits, SAM IoU/stability thresholds, fingerprint weights) are defaults in `GraphConfig` in `graph_common.py`.

## What was tested

- Not run end to end: SAM 2, DINOv3, FAISS and MedGemma were not installed where this code was written.
- Tested on synthetic graphs: triangulation, surroundings, fingerprints and FGW, including the edge cases of 1, 2 and 3 nodes, collinear centroids and duplicate centroids. A graph compared with itself has FGW ≈ 0, and a perturbed copy is closer than an unrelated graph.
- Checked on the real train split: de-duplication (19,654 rows → 2,599 unique images).

Start with `--max-images 50` and `show_graph_examples.py` to check that SAM 2 picks out sensible entities in pathology images before building the full index. The mask thresholds may need tuning.

---

# ARCH as a Second Index

[ARCH](https://warwick.ac.uk/fac/cross_fac/tia/data/arch) (Gamper & Rajpoot, CVPR 2021) is a set of histopathology images with captions, taken from pathology textbooks (`books`) and PubMed articles (`pubmed`). It goes through the same pipelines as PathVQA (CLIP index, graph index), and it can be searched alone or together with PathVQA.

**License:** CC BY-NC-SA 4.0, research use only. If you publish work that uses ARCH, you must cite:
> Gamper, J. and Rajpoot, N. "Multiple Instance Captioning: Learning Representations from Histopathology Textbooks and Articles." CVPR 2021.

## Dataset

| Subset | Zip size | Captions | Images | Fields in `captions.json` |
|---|---|---|---|---|
| books | 5.3 GB | 4,305 | 4,270 | `figure_id`, `letter`, `caption`, `uuid` |
| pubmed | 0.5 GB | 3,309 | 3,309 | `caption`, `uuid` |

- Images are in `<subset>_set/images/<uuid>.png` (books) and `.jpg`/`.png` (pubmed). Captions whose image file is missing are skipped.
- In the books set, the panels of one figure (`letter` A, B, …) share the figure's full caption.
- Each ARCH image is one index entry, with id `arch_<subset>_<uuid>`. In the MedGemma prompt it comes with `Caption: …` in place of the Q/A pairs that PathVQA images have.

## Files

| File | What it does |
|---|---|
| [download_arch.py](download_arch.py) | Downloads and extracts the zips into `data/arch/`. Downloads resume if interrupted, macOS metadata files in the zips are skipped, and the zips are deleted afterwards unless `--keep-zip`. |
| [dedup_arch.py](dedup_arch.py) | Removes ARCH images that duplicate PathVQA test images (see below). |
| [arch_dataset.py](arch_dataset.py) | Reads captions and images. The data folder is set with `--arch-dir` or the `ARCH_DIR` environment variable (default `data/arch`). |
| [build_index.py](build_index.py), [build_graph_index.py](build_graph_index.py) | Take `--dataset arch`. Default output folders are `faiss_arch_clip_index/` and `faiss_arch_graph_index/`. |
| [show_examples.py](show_examples.py), [evaluate.py](evaluate.py) | Take `--index-set pathvqa\|arch\|both`, or explicit lists of folders in `--vector-store-path` / `--graph-index-path`. |
| [show_graph_examples.py](show_graph_examples.py) | Takes several folders in `--graph-index-path`. |

## Running

```bash
# 1. Download (needs ~6 GB for the zips + ~6 GB extracted; zips are removed afterwards)
python download_arch.py                     # both subsets -> data/arch
python download_arch.py --subsets pubmed    # only the 0.5 GB PubMed subset
python download_arch.py --arch-dir /path/to/arch   # elsewhere (then pass --arch-dir or set ARCH_DIR later too)

# 1b. Remove ARCH copies of PathVQA test images (before indexing)
python dedup_arch.py --dry-run              # report only: check data/arch/duplicates_review.png
python dedup_arch.py                        # move the flagged images out

# 2. Index ARCH with both pipelines
python build_index.py --dataset arch                 # CLIP -> faiss_arch_clip_index/
python build_graph_index.py --dataset arch           # graphs -> faiss_arch_graph_index/ (GPU; resumable)
python build_graph_index.py --dataset arch --max-images 50   # quick test first

# 3. Retrieve from PathVQA only, ARCH only, or both
python show_examples.py retrieval --retriever clip  --index-set both --test-idx 0
python show_graph_examples.py --test-idx 0 --graph-index-path faiss_pathvqa_graph_index faiss_arch_graph_index
python evaluate.py --retriever clip       --index-set arch --k 5 --output results/eval_clip_arch_k5.json
python evaluate.py --retriever graph      --index-set both --k 5 --output results/eval_graph_both_k5.json
python evaluate.py --retriever clip_graph --index-set both --k 5 --output results/eval_clip_graph_both_k5.json
```

## How searching both works

When several index folders are given, they are loaded and merged into one FAISS index (LangChain's `merge_from`), so one search ranks PathVQA and ARCH images together.

- **CLIP:** both indexes use the same CLIP model, so their scores are directly comparable.
- **Graph:** the graph indexes must be built with the same graph settings (`graph_config.json`), so fingerprints and FGW distances are comparable. `GraphRetriever` refuses to merge indexes whose settings differ. Build ARCH with the same `--points-per-side`, `--max-nodes`, `--max-side` and model flags you used for PathVQA.
- **clip_graph:** the CLIP shortlist can contain images from both datasets. Each one is matched to its graph entry and re-ranked by FGW.
- **Index balance:** the PathVQA CLIP index has one entry per question (about 7.6 per image), while ARCH has one per image. In a merged CLIP search this means PathVQA fills more of the top-k with repeats of the same image. The graph indexes have one entry per image for both datasets.
- **Evaluation output:** `evaluate.py --output` records which indexes were used. The `train_` / `arch_` prefix of each `retrieved_ids` entry shows which dataset it came from.

## Removing overlap with the PathVQA test set

PathVQA's images were taken from pathology textbooks and the PEIR library, and ARCH's books subset is also from pathology textbooks. If the same figure is in both, searching ARCH could return a PathVQA test image itself, along with a caption that may contain the answer. That would make RAG accuracy look better than it really is. [dedup_arch.py](dedup_arch.py) removes such images before indexing.

**How duplicates are found.** Every ARCH image is compared with every unique PathVQA test image (`--splits test validation` also protects the validation split). An ARCH image is flagged if, for the same test image, either rule holds:
- **Perceptual hash (pHash):** the 64-bit hashes differ in at most `--phash-max` bits (default 8). This catches the same picture after resizing or re-compression.
- **pHash and CLIP together:** at most `--crop-phash-max` bits (default 14) and CLIP cosine at least `--clip-min` (default 0.95). This catches light crops and edits.

CLIP is never used on its own. With CLIP ViT-B/32, unrelated H&E images often score 0.95–0.98 cosine, while true copies can score as low as 0.89–0.93. A CLIP-only threshold of 0.95 would have removed 6 of 10 sampled ARCH images, all of them different pictures.

**Calibration** (real CLIP, real PathVQA test split):

| Pairs checked | Result |
|---|---|
| 367,653 pairs of the 858 distinct test images | pHash ≤ 8 matched only the 5 true duplicate pairs inside the test split. Pairs 10–12 bits apart were already different pictures. pHash ≤ 14 with cosine ≥ 0.95 also matched only true duplicates. |
| Planted copies of test images | A half-size JPEG copy was caught (0 bits). A 90% centre crop was caught (10 bits, cosine 0.954). An 80% crop was **not** caught. |
| 10 real ARCH images | None flagged. Their closest match to any test image was 16–20 bits. |

Heavier crops and partial-figure overlaps can still slip through, so look at the borderline rows.

**What "remove" means.** Flagged images are moved, not deleted, to `<arch_dir>/<subset>_set/images/removed_duplicates/`. The ARCH loader then skips them and reports how many it skipped. `python dedup_arch.py --restore` moves them back.

**Outputs** (in `data/arch/`):
- `duplicates_report.csv`: each flagged ARCH image, plus borderline ones (pHash ≤ `--review-phash-max`, default 16). For each, it lists the matching PathVQA test row, the cosine, the pHash bit difference, whether it was flagged, and its caption.
- `duplicates_review.png`: the first 40 pairs side by side (ARCH | PathVQA), most similar first.
- The script also prints the closest pHash distance per ARCH image (median and 1st percentile).

**Suggested workflow:**
1. Run `--dry-run` and look at the review sheet. If borderline (kept) pairs are real duplicates, raise `--crop-phash-max` or lower `--clip-min`. If flagged pairs are different images, tighten them.
2. Run without `--dry-run`.
3. If the ARCH indexes were already built, refresh them. `build_index.py --dataset arch --overwrite` re-embeds with CLIP. `build_graph_index.py --dataset arch` (no `--overwrite`) rebuilds the FAISS entries from the remaining images and reuses the existing graphs, so SAM 2 does not run again.

## What was tested

- **Archive layout:** read from the real zip files (via HTTP range requests, without downloading them in full). The download script was not run in full; its resume logic is untested.
- **ARCH loading:** `load_arch_records` and image loading tested on the real `captions.json` files plus 5 real images from each subset.
- **Merged retrieval:** tested with real FAISS on mock graph indexes for PathVQA and ARCH. This covered fingerprint search across both, `clip_graph` mapping of PathVQA rows and ARCH ids, skipping ids missing from the graph index, and refusing indexes with different settings.
- **Not run:** SAM 2, DINOv3, CLIP and MedGemma.
- **`dedup_arch.py`:** tested on real ARCH images against a mock PathVQA test split. The split held a half-size, JPEG re-encoded copy of one ARCH image, a duplicate row of it, and unrelated images. pHash distance was 0 bits for the copy and 28 bits between two different ARCH images. The dry run moved nothing, the real run removed exactly that image, the loader skipped it, and `--restore` brought it back. The thresholds were then calibrated with real CLIP on the real PathVQA test split (see above).
