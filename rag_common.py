"""Shared helpers for the PathVQA multimodal RAG baseline.

Extracted from multimodalRAGbaseline.ipynb so the indexing, example and
evaluation scripts use the same embedding model, dataset access and retrieval.
"""

import os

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
DEFAULT_MEDGEMMA_PATH = "../google/medgemma-4b-it"


# ---------------------------------------------------------------------------
# CLIP embedding model (loaded on first use)
# ---------------------------------------------------------------------------
_clip = None


def get_clip():
    global _clip
    if _clip is None:
        clip_model = CLIPModel.from_pretrained(CLIP_MODEL_ID)
        clip_processor = CLIPProcessor.from_pretrained(CLIP_MODEL_ID)
        clip_model.eval()
        _clip = (clip_model, clip_processor)
    return _clip


def _normalize_clip_output(output):
    """Return a normalized 1D numpy vector from CLIP output."""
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

    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze().detach().cpu().numpy()


def embed_image(image_data):
    """Embed image using CLIP."""
    if isinstance(image_data, str):  # If path
        image = Image.open(image_data).convert("RGB")
    else:  # If PIL Image
        image = image_data

    clip_model, clip_processor = get_clip()
    inputs = clip_processor(images=image, return_tensors="pt")
    with torch.no_grad():
        output = clip_model.get_image_features(**inputs)
        return _normalize_clip_output(output)


def embed_text(text):
    """Embed text using CLIP."""
    clip_model, clip_processor = get_clip()
    inputs = clip_processor(
        text=text,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,  # CLIP's max token length
    )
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


# ---------------------------------------------------------------------------
# Vector store + retrieval
# ---------------------------------------------------------------------------
def load_vector_store(vector_store_path=DEFAULT_VECTOR_STORE_PATH):
    if not os.path.isdir(vector_store_path):
        raise FileNotFoundError(
            f"No vector store at '{vector_store_path}'. Run build_index.py first."
        )
    print(f"Loading vector store from {vector_store_path}")
    return FAISS.load_local(
        folder_path=vector_store_path,
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,
    )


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
    parser.add_argument("--vector-store-path", default=DEFAULT_VECTOR_STORE_PATH,
                        help="CLIP index folder (--retriever clip).")
    parser.add_argument("--graph-index-path", default="faiss_pathvqa_graph_index",
                        help="Graph index folder (--retriever graph).")
    parser.add_argument("--shortlist", type=int, default=50,
                        help="Number of unique images re-ranked with FGW (graph / clip_graph).")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="FGW trade-off: 0 = node features only, 1 = graph structure only.")


def build_retrieve_fn(args):
    """Return retrieve(image, k) -> list of Documents for the chosen retriever."""
    if args.retriever == "clip":
        vector_store = load_vector_store(args.vector_store_path)
        return lambda image, k: retrieve_multimodal(vector_store, to_rgb(image), k=k, mode="image")

    from graph_common import GraphRetriever

    retriever = GraphRetriever(args.graph_index_path)
    if args.retriever == "graph":
        return lambda image, k: retriever.retrieve(to_rgb(image), k=k, shortlist=args.shortlist, alpha=args.alpha)

    # clip_graph: CLIP shortlist, FGW re-rank. The CLIP index has one entry per question
    # (~7.6 per image), so fetch extra rows to still get `shortlist` unique images.
    vector_store = load_vector_store(args.vector_store_path)

    def retrieve_clip_graph(image, k):
        image = to_rgb(image)
        clip_docs = retrieve_multimodal(vector_store, image, k=10 * max(args.shortlist, k), mode="image")
        rows = [doc.metadata["index"] for doc in clip_docs]
        return retriever.rerank_candidates(image, rows, k=k, shortlist=args.shortlist, alpha=args.alpha)

    return retrieve_clip_graph


# ---------------------------------------------------------------------------
# MedGemma RAG pipeline
# ---------------------------------------------------------------------------
def load_medgemma(model_path=DEFAULT_MEDGEMMA_PATH):
    from transformers import pipeline

    return pipeline("image-text-to-text", model=model_path)


def create_medgemma_messages(test_image, question, retrieved_docs):
    """Build a chat message: retrieved images (with their Q/A), then the test image and question."""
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
            retrieved_image = get_train_image_by_id(image_id)
        except Exception:
            continue

        content.append({"type": "text", "text": f"Reference image {i} ({image_id}):"})
        content.append({"type": "image", "image": retrieved_image})
        # Graph index entries are unique images carrying all their Q/A pairs
        qa_pairs = doc.metadata.get("qa_pairs") or [
            {"question": doc.metadata["question"], "answer": doc.metadata["answer"]}
        ]
        content.append({
            "type": "text",
            "text": "\n".join(f"Question: {qa['question']}\nAnswer: {qa['answer']}" for qa in qa_pairs),
        })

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
