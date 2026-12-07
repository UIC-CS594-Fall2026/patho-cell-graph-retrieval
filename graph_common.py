"""Entity-graph retrieval for PathVQA images.

Pipeline for one image:
  1. SAM 2 (automatic mask generator) finds the objects.
  2. DINOv3 describes each object: patch tokens averaged inside its mask.
  3. Neighbouring objects are connected with a Delaunay triangulation of the
     mask centroids.
  4. Each object's surroundings are described by the mean DINOv3 feature of its
     graph neighbours.
  5. The graph is summarised into one fingerprint vector (stored in FAISS).

Retrieval for a query image:
  6. FAISS gives a shortlist of train images with similar fingerprints.
  7. The query graph is compared with each shortlisted graph using Fused
     Gromov-Wasserstein (node features + graph structure) and re-ranked.

torch / transformers / sam2 are imported lazily so the graph maths can be used
(and tested) without loading any model.
"""

import json
import os
import pickle
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path
from scipy.spatial import Delaunay, QhullError

DEFAULT_GRAPH_INDEX_PATH = "faiss_pathvqa_graph_index"
GRAPHS_FILE = "graphs.pkl"
CONFIG_FILE = "graph_config.json"


@dataclass
class GraphConfig:
    # Models
    sam_model_id: str = "facebook/sam2.1-hiera-small"
    dino_model_id: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    # Image size fed to SAM (longest side, pixels) and to DINOv3 (square, multiple of 16)
    max_side: int = 512
    dino_size: int = 448
    # SAM 2 automatic mask generator
    points_per_side: int = 32
    pred_iou_thresh: float = 0.7
    stability_score_thresh: float = 0.85
    # Prompts SAM 2 decodes at once. Only affects memory/speed, not the masks, so it is
    # ignored when checking that a resumed build uses the same settings.
    points_per_batch: int = field(default=64, compare=False)
    # Which masks become graph nodes (fractions of the image area)
    min_area_frac: float = 0.0002
    max_area_frac: float = 0.3
    max_nodes: int = 64
    # Fingerprint = weighted mix of (object features, surroundings features, structure stats)
    fingerprint_weights: list = field(default_factory=lambda: [0.45, 0.35, 0.20])

    def save(self, folder):
        with open(os.path.join(folder, CONFIG_FILE), "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def load(cls, folder):
        with open(os.path.join(folder, CONFIG_FILE)) as f:
            return cls(**json.load(f))


def _l2(x, axis=-1, eps=1e-8):
    return x / (np.linalg.norm(x, axis=axis, keepdims=True) + eps)


# ---------------------------------------------------------------------------
# Models (lazy)
# ---------------------------------------------------------------------------
_models = {}


def get_device():
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_sam_generator(cfg):
    key = ("sam", cfg.sam_model_id, cfg.points_per_side, cfg.points_per_batch,
           cfg.pred_iou_thresh, cfg.stability_score_thresh)
    if key not in _models:
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        from sam2.build_sam import build_sam2_hf

        sam_model = build_sam2_hf(cfg.sam_model_id, device=get_device())
        _models[key] = SAM2AutomaticMaskGenerator(
            sam_model,
            points_per_side=cfg.points_per_side,
            points_per_batch=cfg.points_per_batch,
            pred_iou_thresh=cfg.pred_iou_thresh,
            stability_score_thresh=cfg.stability_score_thresh,
        )
    return _models[key]


def get_dino(cfg):
    key = ("dino", cfg.dino_model_id)
    if key not in _models:
        from dotenv import load_dotenv
        from transformers import AutoImageProcessor, AutoModel

        load_dotenv()  # HF_TOKEN for the gated DINOv3 weights
        processor = AutoImageProcessor.from_pretrained(cfg.dino_model_id)
        model = AutoModel.from_pretrained(cfg.dino_model_id).to(get_device()).eval()
        _models[key] = (processor, model)
    return _models[key]


# ---------------------------------------------------------------------------
# Step 1: SAM 2 objects
# ---------------------------------------------------------------------------
def resize_max_side(image, max_side):
    from PIL import Image

    w, h = image.size
    scale = max_side / max(w, h)
    if scale >= 1:
        return image
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)


def segment_objects(image_np, cfg):
    """Return a (n, H, W) bool array of object masks, best masks first."""
    import torch

    h, w = image_np.shape[:2]
    with torch.inference_mode():
        masks = get_sam_generator(cfg).generate(image_np)

    total = h * w
    kept = [m for m in masks
            if cfg.min_area_frac <= m["area"] / total <= cfg.max_area_frac]
    kept.sort(key=lambda m: m["predicted_iou"] * m["stability_score"], reverse=True)
    kept = kept[:cfg.max_nodes]

    if not kept:  # nothing usable: the whole image becomes a single node
        return np.ones((1, h, w), dtype=bool)
    return np.stack([m["segmentation"] for m in kept]).astype(bool)


# ---------------------------------------------------------------------------
# Step 2: DINOv3 object descriptors
# ---------------------------------------------------------------------------
def describe_objects(image, masks, cfg):
    """Average DINOv3 patch tokens inside each mask -> (n, D) unit vectors."""
    import torch
    import torch.nn.functional as F

    processor, model = get_dino(cfg)
    device = next(model.parameters()).device

    size = cfg.dino_size
    arr = np.asarray(image.resize((size, size)), dtype=np.float32) / 255.0
    x = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor(processor.image_mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(processor.image_std, dtype=torch.float32).view(3, 1, 1)
    x = ((x - mean) / std)[None].to(device)

    with torch.inference_mode():
        hidden = model(pixel_values=x).last_hidden_state[0].float().cpu()

    n_reg = getattr(model.config, "num_register_tokens", 0)
    patches = hidden[1 + n_reg:]  # drop CLS + register tokens
    grid = int(round(patches.shape[0] ** 0.5))
    patches = patches[: grid * grid]

    # Fraction of each patch covered by each mask
    weights = F.interpolate(torch.from_numpy(masks).float()[:, None], size=(grid, grid), mode="area")
    weights = weights[:, 0].reshape(len(masks), -1)
    feats = (weights @ patches) / (weights.sum(dim=1, keepdim=True) + 1e-8)
    return _l2(feats.numpy())


# ---------------------------------------------------------------------------
# Step 3: Delaunay graph
# ---------------------------------------------------------------------------
def delaunay_edges(centroids):
    """Undirected edges (m, 2) between neighbouring centroids."""
    n = len(centroids)
    edges = set()
    if n == 2:
        edges.add((0, 1))
    elif n >= 3:
        try:
            for simplex in Delaunay(centroids).simplices:
                a, b, c = sorted(int(v) for v in simplex)
                edges.update({(a, b), (a, c), (b, c)})
        except QhullError:
            # All centroids on a line: chain them in order along that line
            centred = centroids - centroids.mean(0)
            direction = np.linalg.svd(centred, full_matrices=False)[2][0]
            order = np.argsort(centred @ direction)
            edges.update((min(a, b), max(a, b)) for a, b in zip(order[:-1].tolist(), order[1:].tolist()))

    # Any node left without an edge (e.g. duplicate centroids) joins its nearest neighbour
    if n >= 2:
        degree = np.zeros(n, dtype=int)
        for a, b in edges:
            degree[a] += 1
            degree[b] += 1
        dists = np.linalg.norm(centroids[:, None] - centroids[None], axis=-1)
        np.fill_diagonal(dists, np.inf)
        for i in np.where(degree == 0)[0]:
            j = int(np.argmin(dists[i]))
            edges.add((min(i, j), max(i, j)))

    return np.array(sorted(edges), dtype=np.int32).reshape(-1, 2)


def image_to_graph(image, cfg):
    """Run steps 1-3 on a PIL image. Returns the raw graph (what gets stored)."""
    image = resize_max_side(image.convert("RGB"), cfg.max_side)
    image_np = np.asarray(image)
    h, w = image_np.shape[:2]

    masks = segment_objects(image_np, cfg)
    centroids = np.zeros((len(masks), 2), dtype=np.float32)
    for i, m in enumerate(masks):
        ys, xs = np.nonzero(m)
        centroids[i] = (xs.mean() / w, ys.mean() / h)  # normalised (x, y) in [0, 1]

    return {
        "feats": describe_objects(image, masks, cfg).astype(np.float16),
        "centroids": centroids,
        "areas": (masks.reshape(len(masks), -1).sum(1) / (h * w)).astype(np.float32),
        "edges": delaunay_edges(centroids),
    }


# ---------------------------------------------------------------------------
# Step 4: surroundings + structure (derived from the stored graph)
# ---------------------------------------------------------------------------
def neighbour_lists(graph):
    n = len(graph["centroids"])
    nbrs = [[] for _ in range(n)]
    for a, b in graph["edges"]:
        nbrs[a].append(b)
        nbrs[b].append(a)
    return nbrs


def surrounding_features(graph):
    """Mean DINOv3 feature of each node's neighbours -> (n, D) unit vectors."""
    feats = graph["feats"].astype(np.float32)
    nbrs = neighbour_lists(graph)
    out = np.stack([feats[nb].mean(0) if nb else feats[i] for i, nb in enumerate(nbrs)])
    return _l2(out)


def node_vectors(graph):
    """FGW node features: [object ; surroundings], unit norm."""
    own = _l2(graph["feats"].astype(np.float32))
    return np.concatenate([own, surrounding_features(graph)], axis=1) / np.sqrt(2)


def edge_lengths(graph):
    e = graph["edges"]
    if len(e) == 0:
        return np.zeros(0, dtype=np.float32)
    c = graph["centroids"]
    return np.linalg.norm(c[e[:, 0]] - c[e[:, 1]], axis=1)


def structure_matrix(graph):
    """Shortest-path distance along Delaunay edges, scaled to [0, 1]."""
    n = len(graph["centroids"])
    if n == 1:
        return np.zeros((1, 1))
    e = graph["edges"]
    lengths = np.maximum(edge_lengths(graph), 1e-6)
    adj = csr_matrix((np.r_[lengths, lengths], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                     shape=(n, n))
    dist = shortest_path(adj, directed=False)
    finite = dist[np.isfinite(dist)]
    scale = finite.max() if finite.size and finite.max() > 0 else 1.0
    dist = dist / scale
    dist[~np.isfinite(dist)] = 1.0
    return dist


# ---------------------------------------------------------------------------
# Step 5: fingerprint
# ---------------------------------------------------------------------------
def graph_fingerprint(graph, cfg):
    feats = _l2(graph["feats"].astype(np.float32))
    n = len(feats)

    object_part = _l2(feats.mean(0))
    surroundings_part = _l2(surrounding_features(graph).mean(0))

    degree = np.array([len(nb) for nb in neighbour_lists(graph)])
    degree_hist = np.bincount(np.minimum(degree, 10), minlength=11) / n
    lengths = edge_lengths(graph)
    length_hist = (np.histogram(np.clip(lengths, 0, 0.5), bins=10, range=(0, 0.5))[0] / len(lengths)
                   if len(lengths) else np.zeros(10))
    log_area = np.clip(np.log10(graph["areas"] + 1e-8), -4, 0)
    area_hist = np.histogram(log_area, bins=10, range=(-4, 0))[0] / n
    node_count = [min(n, cfg.max_nodes) / cfg.max_nodes]
    structure_part = _l2(np.concatenate([degree_hist, length_hist, area_hist, node_count]))

    w = np.sqrt(np.asarray(cfg.fingerprint_weights, dtype=np.float32))
    fp = np.concatenate([w[0] * object_part, w[1] * surroundings_part, w[2] * structure_part])
    return _l2(fp).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 7: Fused Gromov-Wasserstein
# ---------------------------------------------------------------------------
def fgw_distance(g1, g2, alpha=0.5):
    """FGW distance: (1 - alpha) * feature cost + alpha * structure cost. Lower = more similar."""
    import ot

    x1, x2 = node_vectors(g1), node_vectors(g2)
    feature_cost = np.clip(1.0 - x1 @ x2.T, 0, None).astype(np.float64)
    c1, c2 = structure_matrix(g1), structure_matrix(g2)
    p, q = ot.unif(len(x1)), ot.unif(len(x2))
    return float(ot.gromov.fused_gromov_wasserstein2(
        feature_cost, c1, c2, p, q, loss_fun="square_loss", alpha=alpha
    ))


# ---------------------------------------------------------------------------
# Index loading + retrieval (steps 6-7)
# ---------------------------------------------------------------------------
def save_graphs(graphs, folder):
    os.makedirs(folder, exist_ok=True)
    tmp = os.path.join(folder, GRAPHS_FILE + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(graphs, f)
    os.replace(tmp, os.path.join(folder, GRAPHS_FILE))


def load_graphs(folder):
    path = os.path.join(folder, GRAPHS_FILE)
    if not os.path.exists(path):
        return {}
    with open(path, "rb") as f:
        return pickle.load(f)


def precomputed_embeddings():
    """LangChain needs an Embeddings object; fingerprints are always passed in directly."""
    from langchain_core.embeddings import Embeddings

    class PrecomputedEmbeddings(Embeddings):
        def embed_documents(self, texts):
            raise NotImplementedError("Graph fingerprints are computed with graph_fingerprint().")

        def embed_query(self, text):
            raise NotImplementedError("Graph fingerprints are computed with graph_fingerprint().")

    return PrecomputedEmbeddings()


class GraphRetriever:
    def __init__(self, index_path=DEFAULT_GRAPH_INDEX_PATH):
        from langchain_community.vectorstores import FAISS

        if not os.path.exists(os.path.join(index_path, "index.faiss")):
            raise FileNotFoundError(f"No graph index at '{index_path}'. Run build_graph_index.py first.")
        print(f"Loading graph index from {index_path}")
        self.cfg = GraphConfig.load(index_path)
        self.graphs = load_graphs(index_path)
        self.vector_store = FAISS.load_local(
            folder_path=index_path,
            embeddings=precomputed_embeddings(),
            allow_dangerous_deserialization=True,
        )

    def retrieve(self, image, k=10, shortlist=50, alpha=0.5, return_query_graph=False):
        """Shortlist by fingerprint in FAISS, then re-rank the shortlist by FGW distance."""
        query_graph = image_to_graph(image, self.cfg)
        fingerprint = graph_fingerprint(query_graph, self.cfg)

        candidates = self.vector_store.similarity_search_with_score_by_vector(
            fingerprint, k=max(shortlist, k)
        )
        scored = []
        for doc, fp_distance in candidates:
            dist = fgw_distance(query_graph, self.graphs[doc.metadata["image_id"]], alpha=alpha)
            doc.metadata = {**doc.metadata,
                            "fingerprint_distance": float(fp_distance),
                            "fgw_distance": dist}
            scored.append((dist, doc))
        scored.sort(key=lambda item: item[0])

        docs = [doc for _, doc in scored[:k]]
        return (docs, query_graph) if return_query_graph else docs

    def _docs_by_train_row(self):
        """Map every train row index to the graph-index Document of its (de-duplicated) image."""
        if not hasattr(self, "_row_map"):
            self._row_map = {}
            for doc_id in self.vector_store.index_to_docstore_id.values():
                doc = self.vector_store.docstore.search(doc_id)
                for row in doc.metadata["rows"]:
                    self._row_map[row] = doc
        return self._row_map

    def rerank_candidates(self, image, candidate_rows, k=10, shortlist=50, alpha=0.5):
        """Re-rank externally shortlisted train rows (e.g. from CLIP) by FGW distance.

        candidate_rows: train row indices, best first. Rows of the same image are merged,
        and images missing from the graph index (e.g. a --max-images build) are skipped.
        """
        from langchain_core.documents import Document

        row_map = self._docs_by_train_row()
        candidates, seen = [], set()
        for rank, row in enumerate(candidate_rows, start=1):
            doc = row_map.get(row)
            if doc is None or doc.metadata["image_id"] in seen:
                continue
            seen.add(doc.metadata["image_id"])
            candidates.append((rank, doc))
            if len(candidates) == max(shortlist, k):
                break

        query_graph = image_to_graph(image, self.cfg)
        scored = []
        for candidate_rank, doc in candidates:
            dist = fgw_distance(query_graph, self.graphs[doc.metadata["image_id"]], alpha=alpha)
            scored.append((dist, Document(page_content=doc.page_content,
                                          metadata={**doc.metadata,
                                                    "candidate_rank": candidate_rank,
                                                    "fgw_distance": dist})))
        scored.sort(key=lambda item: item[0])
        return [doc for _, doc in scored[:k]]
