"""Shared helpers for the PathVQA multimodal RAG baseline.

Extracted from multimodalRAGbaseline.ipynb so the indexing, example and
evaluation scripts use the same embedding model, dataset access and retrieval.
Indexed images come from PathVQA train (ids 'train_<row>', with Q/A pairs) or
ARCH (ids 'arch_<subset>_<uuid>', with captions).
"""

import os

import numpy as np
import torch
from datasets import load_dataset
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

load_dotenv()

CLIP_MODEL_ID = "openai/clip-vit-base-patch32"
DATASET_ID = "flaviagiammarino/path-vqa"
DEFAULT_VECTOR_STORE_PATH = "faiss_pathvqa_index_baseline"
DEFAULT_GRAPH_INDEX_PATH = "faiss_pathvqa_graph_index"
ARCH_VECTOR_STORE_PATH = "faiss_arch_clip_index"
ARCH_GRAPH_INDEX_PATH = "faiss_arch_graph_index"
DEFAULT_MEDGEMMA_PATH = "../google/medgemma-4b-it"


# ---------------------------------------------------------------------------
# CLIP embedding model (loaded on first use, on the GPU when there is one)
# ---------------------------------------------------------------------------
_clip = None
CLIP_BATCH_SIZE = 64


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_clip():
    global _clip
    if _clip is None:
        device = get_device()
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID).to(device)
        clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        clip_model.eval()
        print(f"CLIP on {device}")
        _clip = (clip_model, clip_processor)
    return _clip


def _clip_features(output):
    """Pull the (batch, dim) feature tensor out of a CLIP output."""
    if isinstance(output, torch.Tensor):
        features = output
    elif hasattr(output, "image_embeds") and output.image_embeds is not None:
        features = output.image_embeds
    elif hasattr(output, "text_embeds") and output.text_embeds is not None:
        features = output.text_embeds
    elif hasattr(output, "pooler_output") and output.pooler_output is not None:
        features = output.pooler_output
    elif hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        features = output.last_hidden_state[:, 0, :]
    else:
        raise ValueError("Unsupported CLIP output format")
    return features


def _normalize_clip_output(output):
    """Return a normalized 1D numpy vector from CLIP output."""
    features = _clip_features(output)
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().detach().float().cpu().numpy()


def embed_images(images, batch_size=CLIP_BATCH_SIZE):
    """Embed a list of PIL images with CLIP, batch_size at a time -> (n, dim) unit vectors."""
    clip_model, clip_processor = get_clip()
    device = next(clip_model.parameters()).device
    chunks = []
    for start in range(0, len(images), batch_size):
        inputs = clip_processor(images=images[start:start + batch_size], return_tensors="pt").to(device)
        with torch.no_grad():
            features = _clip_features(clip_model.get_image_features(**inputs))
        features = features / features.norm(dim=-1, keepdim=True)
        chunks.append(features.detach().float().cpu().numpy())
    if not chunks:
        return np.zeros((0, clip_model.config.projection_dim), dtype=np.float32)
    return np.concatenate(chunks)


def embed_image(image_data):
    """Embed image using CLIP."""
    if isinstance(image_data, str):  # If path
        image = Image.open(image_data).convert("RGB")
    else:  # If PIL Image
        image = image_data
    return embed_images([image])[0]


def embed_text(text):
    """Embed text using CLIP."""
    clip_model, clip_processor = get_clip()
    inputs = clip_processor(
        text=text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,  # CLIP's max token length
    ).to(next(clip_model.parameters()).device)
    with torch.no_grad():
        output = clip_model.get_text_features(**inputs)
        return _normalize_clip_output(output)


class CLIPTextEmbeddings(Embeddings):
    """LangChain Embeddings adapter backed by CLIP text encoder."""

    def embed_documents(self, texts):
        return [embed_text(text).tolist() for text in texts]

    def embed_query(self, text):
        return embed_text(text).tolist()


embedding_model = CLIPTextEmbeddings()


# ---------------------------------------------------------------------------
# Dataset helpers
# ---------------------------------------------------------------------------
_dataset = None


def get_dataset():
    """Load PathVQA once and reuse it."""
    global _dataset
    if _dataset is None:
        _dataset = load_dataset(DATASET_ID)
    return _dataset


def to_rgb(image):
    return image.convert("RGB") if hasattr(image, "convert") else Image.open(image).convert("RGB")


def get_train_image_by_id(image_id):
    """Load a PathVQA train image from ds['train'] using ids like 'train_123'."""
    if not isinstance(image_id, str) or not image_id.startswith("train_"):
        raise ValueError(f"Unsupported image_id format: {image_id}")

    idx = int(image_id.split("_", 1)[1])
    train_split = get_dataset()["train"]
    if idx < 0 or idx >= len(train_split):
        raise IndexError(f"image_id out of bounds for train split: {image_id}")

    return to_rgb(train_split[idx]["image"])


def get_image_by_id(image_id):
    """Load any indexed image: 'train_<row>' (PathVQA) or 'arch_<subset>_<uuid>' (ARCH)."""
    if image_id.startswith("arch_"):
        from arch_dataset import get_arch_image_by_id

        return get_arch_image_by_id(image_id)
    return get_train_image_by_id(image_id)


def context_text(metadata):
    """The text that goes with a retrieved image: its Q/A pairs (PathVQA) or caption (ARCH)."""
    if metadata.get("source") == "arch":
        return f"Caption: {metadata['caption']}"
    # Graph index entries are unique images carrying all their Q/A pairs
    qa_pairs = metadata.get("qa_pairs") or [{"question": metadata["question"], "answer": metadata["answer"]}]
    return "\n".join(f"Question: {qa['question']}\nAnswer: {qa['answer']}" for qa in qa_pairs)


def short_context(metadata, width=40):
    """One or two short lines for figure titles and printouts."""
    if metadata.get("source") == "arch":
        return f"Caption: {metadata['caption'][:width]}"
    return f"Q: {metadata['question'][:width]}\nA: {metadata['answer'][:width]}"


# ---------------------------------------------------------------------------
# Vector store + retrieval
# ---------------------------------------------------------------------------
def load_vector_store(vector_store_paths=DEFAULT_VECTOR_STORE_PATH):
    """Load one CLIP index, or several merged into one (e.g. PathVQA + ARCH)."""
    if isinstance(vector_store_paths, str):
        vector_store_paths = [vector_store_paths]

    merged = None
    for path in vector_store_paths:
        if not os.path.isdir(path):
            raise FileNotFoundError(f"No vector store at '{path}'. Run build_index.py first.")
        print(f"Loading vector store from {path}")
        store = FAISS.load_local(
            folder_path=path,
            embeddings=embedding_model,
            allow_dangerous_deserialization=True,
        )
        if merged is None:
            merged = store
        else:
            merged.merge_from(store)
    return merged


def retrieve_multimodal(vector_store, query, k=5, mode="text"):
    """Unified retrieval using CLIP embeddings for text or image queries."""
    if mode == "image":
        query_embedding = embed_image(query)
    elif mode == "text":
        query_embedding = embed_text(query)
    else:
        raise ValueError("mode must be either 'text' or 'image'")

    return vector_store.similarity_search_by_vector(embedding=query_embedding, k=k)


def add_retriever_args(parser):
    """Command-line options shared by show_examples.py and evaluate.py."""
    parser.add_argument("--retriever", choices=["clip", "graph", "clip_graph"], default="clip",
                        help="clip: CLIP image embeddings (baseline). graph: SAM 2 + DINOv3 entity graphs, "
                             "shortlisted by graph fingerprint. clip_graph: shortlisted by CLIP, "
                             "re-ranked by graph FGW distance.")
    parser.add_argument("--vector-store-path", nargs="+", default=[DEFAULT_VECTOR_STORE_PATH],
                        help="CLIP index folder(s) (clip / clip_graph). Several are searched together.")
    parser.add_argument("--graph-index-path", nargs="+", default=[DEFAULT_GRAPH_INDEX_PATH],
                        help="Graph index folder(s) (graph / clip_graph). Several are searched together.")
    parser.add_argument("--index-set", choices=["pathvqa", "arch", "both"], default=None,
                        help="Shortcut for the default index folders of PathVQA, ARCH or both "
                             "(overrides --vector-store-path / --graph-index-path).")
    parser.add_argument("--arch-dir", default=None,
                        help="Where download_arch.py put ARCH (default: $ARCH_DIR or data/arch).")
    parser.add_argument("--shortlist", type=int, default=50,
                        help="Number of unique images re-ranked with FGW (graph / clip_graph).")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="FGW trade-off: 0 = node features only, 1 = graph structure only.")


def build_retrieve_fn(args):
    """Return retrieve(image, k) -> list of Documents for the chosen retriever."""
    if args.index_set:
        clip_paths = {"pathvqa": [DEFAULT_VECTOR_STORE_PATH], "arch": [ARCH_VECTOR_STORE_PATH],
                      "both": [DEFAULT_VECTOR_STORE_PATH, ARCH_VECTOR_STORE_PATH]}
        graph_paths = {"pathvqa": [DEFAULT_GRAPH_INDEX_PATH], "arch": [ARCH_GRAPH_INDEX_PATH],
                       "both": [DEFAULT_GRAPH_INDEX_PATH, ARCH_GRAPH_INDEX_PATH]}
        args.vector_store_path = clip_paths[args.index_set]
        args.graph_index_path = graph_paths[args.index_set]
    if args.arch_dir:
        from arch_dataset import set_arch_dir

        set_arch_dir(args.arch_dir)

    if args.retriever == "clip":
        vector_store = load_vector_store(args.vector_store_path)
        return lambda image, k: retrieve_multimodal(vector_store, to_rgb(image), k=k, mode="image")

    from graph_common import GraphRetriever

    retriever = GraphRetriever(args.graph_index_path)
    if args.retriever == "graph":
        return lambda image, k: retriever.retrieve(to_rgb(image), k=k, shortlist=args.shortlist, alpha=args.alpha)

    # clip_graph: CLIP shortlist, FGW re-rank. The PathVQA CLIP index has one entry per question
    # (~7.6 per image), so fetch extra entries to still get `shortlist` unique images.
    vector_store = load_vector_store(args.vector_store_path)

    def retrieve_clip_graph(image, k):
        image = to_rgb(image)
        clip_docs = retrieve_multimodal(vector_store, image, k=10 * max(args.shortlist, k), mode="image")
        image_ids = [doc.metadata["image_id"] for doc in clip_docs]
        return retriever.rerank_candidates(image, image_ids, k=k, shortlist=args.shortlist, alpha=args.alpha)

    return retrieve_clip_graph


# ---------------------------------------------------------------------------
# MedGemma RAG pipeline
# ---------------------------------------------------------------------------
def load_medgemma(model_path=DEFAULT_MEDGEMMA_PATH):
    from transformers import pipeline

    return pipeline("image-text-to-text", model=model_path)


def create_medgemma_messages(test_image, question, retrieved_docs):
    """Build a chat message: retrieved images (with their Q/A or caption), then the test image and question."""
    content = [{
        "type": "text",
        "text": "Here are reference pathology images, each with a related question and answer:",
    }]

    # Context: retrieved images
    for i, doc in enumerate(retrieved_docs, start=1):
        image_id = doc.metadata.get("image_id")
        if not image_id:
            continue

        try:
            retrieved_image = get_image_by_id(image_id)
        except Exception:
            continue

        content.append({"type": "text", "text": f"Reference image {i} ({image_id}):"})
        content.append({"type": "image", "image": retrieved_image})
        content.append({"type": "text", "text": context_text(doc.metadata)})

    # Query: test image and question
    content.append({"type": "text", "text": "Test image:"})
    content.append({"type": "image", "image": test_image})
    content.append({
        "type": "text",
        "text": (
            f"Question: {question}\n"
            "Answer the question about the test image. Use the reference images as context "
            "only where they are relevant. Give a short answer."
        ),
    })

    return [{"role": "user", "content": content}]


def multimodal_rag_pipeline(pipe, retrieve_fn, test_image, question, k=10, max_new_tokens=200):
    """Retrieve k similar train images and answer the question about the test image."""
    test_image = to_rgb(test_image)
    retrieved_docs = retrieve_fn(test_image, k)
    messages = create_medgemma_messages(test_image, question, retrieved_docs)

    output = pipe(text=messages, max_new_tokens=max_new_tokens)
    answer = output[0]["generated_text"][-1]["content"]

    return answer, retrieved_docs
