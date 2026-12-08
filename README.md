# PATHO-CELL GRAPH RETRIEVAL

Build graph from neighboring entities (cell, neclei, particles) in an image and index them to retrieve close images to the query image.

Required video description [Multimodal retrieval with image-entity-graph indexes](https://youtu.be/O6UG9WtgTEc)

## CS 594: Vector Databases — Programming Project

**University of Illinois Chicago | Fall 2026**

**Instructor:** A. Asudeh

**Course website:** https://asudeh.github.io/teaching/archive/cs594fall26

## Project: VectorDB + RAG for Pathology

Pathology images contain rich visual information but often have limited descriptive metadata.

The goal of this programming project is to investigate whether existing image descriptions, combined with vector similarity search and retrieval-augmented generation (RAG), can provide useful descriptive information about pathology images.

Students will develop a system that integrates vector embeddings, vector database retrieval, and RAG to explore this question.

## Project Description:

**Project by** Md Shihab Shahriar, University of Illinois Chicago

**Goal** Build graph from neighboring entities (cell, neclei, particles) in an image and index them to retrieve close images to the query image.

**Step by step process or how the system functions**

1. First to use the SAM 2 model to find the entities using segmentation
2. Then describe each object using DinoV3
3. Connect neighbouring objects with Delaunay triangulation to make a graph.
4. Summarise each graph into a fingerprint and store it in FAISS.
5. First get a shortlist of images usig CLIP embeddings stored in FAISS.
5. Compare the query graph to each shortlisted image graph directly using Fused Gromov-Wasserstein.

**Dataset: PathVQA**

- 4,998 pathology images
- 32,799 question-answer pairs
- Derived from pathology textbooks and the Pathology Education Informational Resource (PEIR)

Dataset: https://huggingface.co/datasets/flaviagiammarino/path-vqa

**Dataset: ARCH**

- 15,164 images pathology images
- 11,816 bags, Each bag contains one or more images and their associated textual descriptions.
- Textbooks and PubMed articles; multi-image bags with one caption

Dataset: https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/ARCH.md

## Implementation details

2. I used FAISS for the vector database
2. I used openai/clip-vit-base-patch32 for CLIP embeddings
3. I used google/medgemma-4b-it for the generation model.
4. I used "facebook/sam2.1-hiera-small" for segmentation
5. I used "facebook/dinov3-vits16-pretrain-lvd1689m" for object description
6. I shortlisted using CLIP embeddings and chose from the shortlist using graph similarity or FGW

## Evaluations

All runs use first 200 PathVQA test questions (`--subset-size 200`), top `--k 10` retrieved images, exact-match accuracy. For `graph` and `clip_graph`, a shortlist of 50 images (`--shortlist 50`) is re-ranked with Fused Gromov-Wasserstein (`--alpha 0.5`).

| # | Retriever | Index | Shortlist (50) from | Ranked by | Command |
|---|-----------|-------|---------------------|-----------|---------|
| 1 | `clip` | PathVQA train | – | CLIP cosine | 21.00% |
| 2 | `clip` | ARCH | – | CLIP cosine | 1.00% |
| 3 | `clip` | PathVQA + ARCH | – | CLIP cosine | 21.00% |
| 4 | `graph` | PathVQA train | graph fingerprint | FGW | 10.50% |
| 5 | `graph` | ARCH | graph fingerprint | FGW | 1.50% |
| 6 | `graph` | PathVQA + ARCH | graph fingerprint | FGW | 11.00% |
| 7 | `clip_graph` | PathVQA train | CLIP | FGW | 12.00% |
| 8 | `clip_graph` | ARCH | CLIP | FGW | 1.50%
| 9 | `clip_graph` | PathVQA + ARCH | CLIP | FGW | 14.00% |


## Usage

Using baseline multimodal RAG
```bash
pip install -r requirements.txt
python build_index.py                      # --max-samples N for a quick subset, --batch-size N for GPU memory
python show_examples.py retrieval --test-idx 0 --k 5
python show_examples.py rag --k 10         # random test row
python evaluate.py --subset-size 50 --k 10 --output results/eval_k10.json
```
Using image graph indexed RAG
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

Using ARCH dataset with RAG pipeline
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

## Thought and Action Process

1. I was not familier with how RAG is used for images and specially to niche domains. So, I gave the following prompt to Claude 5.5 (Thinking: Extra) to better understand the overall picture.
"Do a deep research on ways and ideas on how we can apply a RAG architecture for a niche domain where we have images and we need to answer various questions about the images. Give additional insights or ideas on using dino v3 or diffusion models or adaptive RAG or vector database indexes in such a system"

I was previously fascinated by how good dino v3 is and some usage of diffusion models and use of RAG when needed. I wanted to use those so I included them in the prompt.

It created a document which I have exported here as a markdown file. ([Multimodal RAG for niche image QA](Multimodal%20RAG%20for%20niche%20image%20QA.md))

The document is a pain to read but it gave me some good insights and some relevant papers.

2. I then asked Claude 5.5 (Thinking: Medium) to give me some more insights about pathology as I felt I need to understand more about it to start.

It created another document which I have exported here as a markdown file. ([Retrieval in computational pathology tasks and datasets](Retrieval%20in%20computational%20pathology%20tasks%20and%20datasets.md))

The document is much shorter but was a bit difficult to understand. So I prompted it to add some primer about pathology for those who are not familier.

"for me the Retrieval in computational pathology: tasks and datasets. is too hard to understand as I am not from a medical background for example what are WSI, patch images or corpora difference between image text corpora? are the VQA images and image-text corpora images same? do all datasets contain same type of pathology images? can I use another as a retrieval dataset for another? A lot of questions"

3. I got interested in the PathRAG paper listed in the documents. I read the paper and got to know how they used cell graph to better generate answers. However, their title is a little misleading as they do not use any retrieval instead they use an expert model.

4. Right now my goal is to use the cell graph to retrieve similar images in the training portion and use their Question and Answers as descriptions to give the model.

5. Initially I implemented a baseline RAG pipeline following a youtube video related to this github repository https://github.com/krishnaik06/Agentic-LanggraphCrash-course.git

6. I added some additional functionality like using the path-vqa training subset to create the index. I used "openai/clip-vit-base-patch32" for embedding the images.

7. After some research I found a multimodal medical text and image comprehension model, " google/medgemma-4b-it" which is perfect for my use case. From the model page in huggingface, "MedGemma is a collection of Gemma 3 variants that are trained for performance on medical text and image comprehension".

8. I added the functionality to visualize examples from the test subset and check how the retrieval works (I used copilot to help me here).

9. I also added a QA with retrieval pipeline using "google/medgemma-4b-it" where it uses retrieval from the training subset index that I created earlier to answer questions in path-vqa. A simple pipeline was already there from the gihub repository I just edited it to adapt it to the dataset (I used copilot to help me here).

10. Now, with the pipeline working in the notebook I told Claude 5.5 (Thinking: Medium) to
"Now from the notebook create seperate scripts to use the part of embedding model to create embeddings from the training part and store them in FAISS as a seperate script. The part about showing the examples as another script. The part about evaluation as another script. Create a requirements.txt for libraries installed."
This should help me implement the actual retrieval with cell-graph.

11. I also created a README_LLM.md for all the information created by LLMs regarding the project.

12. For the graph similarity retrieval part the idea came from a paper named [Path-RAG](https://arxiv.org/pdf/2411.17073) which uses pathVQA dataset for RAG.

"For analyzing this, cell graphs of cancer have been generated based on pathology images showing the distinct features compared with healthy cells at the cellular level and at the tissue level Gunduz et al. (2004). Cell graphs are one kind of entity graph where nodes and edges of the graphs denote tissue entities and
their interactions. The entities can be nuclei, tissue regions, and glands. Entity graphs can simultaneously capture local entity environment and global
tissue composition, illustrating an ideal way to capture domain-specific knowledge in pathology images. Entity graphs can improve the efficiency in diagnosis
considering that only diagnostically relevant entities
have been analyzed, instead of analyzing the entire
pathology images Shaban et al. (2020). Generating
entity graphs requires a complex workflow including
stain normalization, tissue detection, entity detection, entity encoding, and constructing graph topology. HistoCartography is an open-source Python library that unifies a set of histology image manipulation tools to build entity graphs Graham et al. (2019); Ahmedt-Aristizabal et al. (2022), including
stain normalization, tissue detection, nuclei detection, tissue component detection, feature extraction, and cell graph builders."

They use cell graphs but I saw the images in pathVQA are actually not all cell images. I wanted to use something more general. So, I decided to first segment the image then use vectors to describe each segmented object. Here, I found out SAM 2 is the best for segmentation and Dinov3 is the best for describing each object. I couldnt understand how to make the graph for similarity because I actually need approximate neighbor search. I explored about graph search similarity and Delaunay triangulation intrigued me since this was taught in class. The part about comparing the graph with Fused Gromov-Wasserstein was suggested by Claude from prior research papers related to almost similar graph comparison. 

13. Then I used the following prompt to build the scripts (Claude code: Opus 5.5 Medium)
"I want to use graphs to check similar images in terms of how the entities are arranged. The main idea I have is:
First to use the SAM 2 model to find the objects
Then describe each object using DinoV3
Connect neighbouring objects with Delaunay triangulation to make a graph.
Describe each object's surroundings
Summarise each graph into a fingerprint and store it in FAISS like we did
shortlist of images with similar fingerprints.
Compare the query graph to each shortlisted graph directly using Fused Gromov-Wasserstein
Write the code to similarly use pathvqa training set.
write instructions to run in README_LLM.md"

14. To combine the two rankings from general CLIP embedding retrieval and graph retrieval I made the decision to use CLIP shortlist first (top 50) then use graph retrieval (top 5 or 10) because only graph retrieval examples didnt show much similarity upon inspection of a few examples.

15. In practice I upon viewing a few retrieval examples felt the retrieved images may be similar but since the training subset is also a VQA dataset the retrieved images and their questions and and answers were not helping much. So I looked for a pathology image captioned dataset and found ARCH to be very similar to pathVQA.

16. I indexed ARCH after checking if there are any duplicated images from the test subset of pathVQA. I wanted to retrieve from both pathVQA training subset and ARCH. So, I used the following prompt (Claude code: Opus 5.5 Medium)
"I want to use ARCH dataset as an index as well. Add the scripts to download it , put it in the same pipeline to index it, can I retrieve from both indexes?"

## Suggested Resources

**Dataset: PathVQA**

- 4,998 pathology images
- 32,799 question-answer pairs
- Derived from pathology textbooks and the Pathology Education Informational Resource (PEIR)

Dataset: https://huggingface.co/datasets/flaviagiammarino/path-vqa

**Embedding model: PLIP**

Pathology Language-Image Pretraining (PLIP) is a candidate model for generating pathology image embeddings.

Repository: https://github.com/pathologyfoundation/plip

These resources are recommended starting points. The implementation design and evaluation methodology should be documented by each team.

## Project Documentation

Each team should update this README with:

- Team members and responsibilities
- System architecture and implementation choices
- Installation instructions and dependencies
- Instructions for running the system
- Evaluation methodology and experimental results
- Known limitations

## Academic Integrity and LLM Usage

All submitted work must be original.

Students must explicitly document how they used LLMs. LLMs may be used to understand concepts, locate and understand papers, and assist with syntax-level issues. LLM-generated algorithm designs and vibe coding are not permitted.

Refer to the course syllabus and slides for the complete academic integrity and late-submission policies.
