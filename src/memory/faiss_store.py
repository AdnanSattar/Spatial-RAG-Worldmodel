"""
Faiss Memory Store for Spatial-RAG World Model

Local vector store using Faiss with RTree spatial indexing.
Suitable for development, testing, and single-node deployments.

Backend: Faiss (CPU) + RTree for spatial queries
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import faiss

    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False

try:
    from rtree import index as rtree_index

    RTREE_AVAILABLE = True
except ImportError:
    RTREE_AVAILABLE = False


@dataclass
class FaissConfig:
    """Configuration for Faiss store."""

    dim: int = 512
    index_factory: str = "Flat"  # Options: Flat, IVF100,Flat, HNSW32, etc.
    use_gpu: bool = False
    metric: str = "IP"  # IP (inner product) or L2


class FaissMemoryStore:
    """
    Faiss memory store with RTree for spatial filtering.

    Combines Faiss for efficient KNN search with RTree for
    spatial bounding box queries.

    Args:
        config: FaissConfig with index settings
        use_spatial_index: Whether to build RTree spatial index
    """

    def __init__(
        self, config: Optional[FaissConfig] = None, use_spatial_index: bool = True
    ):
        if not FAISS_AVAILABLE:
            raise ImportError(
                "faiss-cpu not installed. " "Install with: pip install faiss-cpu"
            )

        self.config = config or FaissConfig()
        self.dim = self.config.dim
        self.use_spatial_index = use_spatial_index and RTREE_AVAILABLE

        # Build Faiss index
        metric = (
            faiss.METRIC_INNER_PRODUCT
            if self.config.metric == "IP"
            else faiss.METRIC_L2
        )

        if self.config.index_factory == "Flat":
            if metric == faiss.METRIC_INNER_PRODUCT:
                self.index = faiss.IndexFlatIP(self.dim)
            else:
                self.index = faiss.IndexFlatL2(self.dim)
        else:
            self.index = faiss.index_factory(
                self.dim, self.config.index_factory, metric
            )

        # Metadata storage
        self.ids: List[str] = []
        self.metadata: Dict[str, Dict[str, Any]] = {}
        self.id_to_idx: Dict[str, int] = {}

        # RTree spatial index
        if self.use_spatial_index:
            p = rtree_index.Property()
            p.dimension = 2  # 2D spatial index (x, y)
            self.rtree = rtree_index.Index(properties=p)
        else:
            self.rtree = None

        self.next_idx = 0
        self._trained = False
        self._training_vecs: List[np.ndarray] = []

    def _maybe_train(self, vec: np.ndarray):
        """Train index if needed (for IVF, etc.)."""
        if not self.index.is_trained:
            self._training_vecs.append(vec)
            if len(self._training_vecs) >= 100:  # Min training samples
                train_data = np.vstack(self._training_vecs).astype("float32")
                self.index.train(train_data)
                self._trained = True
                # Add all training vectors
                for v in self._training_vecs:
                    self.index.add(v.reshape(1, -1).astype("float32"))
                self._training_vecs = []

    def add(self, id_str: str, vec: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """
        Add a latent vector with metadata.

        Args:
            id_str: Unique identifier
            vec: Latent vector [dim]
            metadata: Payload dict with position, etc.

        Returns:
            success: Whether operation succeeded
        """
        assert (
            vec.shape[0] == self.dim
        ), f"Vector dimension mismatch: {vec.shape[0]} != {self.dim}"

        vec = vec.astype("float32")

        # Handle index training
        if not self.index.is_trained:
            self._maybe_train(vec)
            if not self._trained:
                # Still collecting training data
                self.ids.append(id_str)
                self.metadata[id_str] = metadata
                self.id_to_idx[id_str] = self.next_idx
                self.next_idx += 1
                return True

        # Normalize for cosine similarity if using IP
        if self.config.metric == "IP":
            vec = vec / (np.linalg.norm(vec) + 1e-8)

        # Add to Faiss
        self.index.add(vec.reshape(1, -1))

        # Store metadata
        self.ids.append(id_str)
        self.metadata[id_str] = metadata
        self.id_to_idx[id_str] = self.next_idx

        # Add to spatial index
        if self.use_spatial_index:
            pos = metadata.get("position")
            if pos:
                x, y = pos.get("x", 0), pos.get("y", 0)
                # Insert point as tiny bbox
                self.rtree.insert(
                    self.next_idx, (x - 1e-6, y - 1e-6, x + 1e-6, y + 1e-6), obj=id_str
                )

        self.next_idx += 1
        return True

    def add_batch(
        self, ids: List[str], vecs: np.ndarray, metadata_list: List[Dict[str, Any]]
    ) -> bool:
        """
        Add a batch of vectors.

        Args:
            ids: List of identifiers
            vecs: Batch of vectors [B, dim]
            metadata_list: List of metadata dicts

        Returns:
            success: Whether operation succeeded
        """
        for id_str, vec, meta in zip(ids, vecs, metadata_list):
            self.add(id_str, vec, meta)
        return True

    def knn(
        self,
        query_vec: np.ndarray,
        k: int = 10,
        candidate_ids: Optional[List[str]] = None,
    ) -> Tuple[List[str], List[np.ndarray], List[Dict[str, Any]]]:
        """
        K-nearest neighbor search.

        Args:
            query_vec: Query vector [dim]
            k: Number of neighbors
            candidate_ids: Optional list of IDs to restrict search

        Returns:
            ids: List of result IDs
            vecs: List of result vectors
            metas: List of metadata dicts
        """
        if self.index.ntotal == 0:
            return [], [], []

        query_vec = query_vec.astype("float32")

        # Normalize for cosine similarity
        if self.config.metric == "IP":
            query_vec = query_vec / (np.linalg.norm(query_vec) + 1e-8)

        # Search more than k if we need to filter
        search_k = k * 3 if candidate_ids else k
        search_k = min(search_k, self.index.ntotal)

        D, I = self.index.search(query_vec.reshape(1, -1), search_k)

        ids_out = []
        vecs_out = []
        metas_out = []

        candidate_set = set(candidate_ids) if candidate_ids else None

        for idx in I[0]:
            if idx < 0 or idx >= len(self.ids):
                continue

            id_str = self.ids[idx]

            # Filter by candidates if provided
            if candidate_set and id_str not in candidate_set:
                continue

            ids_out.append(id_str)

            # Reconstruct vector
            if hasattr(self.index, "reconstruct"):
                vecs_out.append(self.index.reconstruct(int(idx)))
            else:
                # For indexes that don't support reconstruction
                vecs_out.append(np.zeros(self.dim, dtype=np.float32))

            metas_out.append(self.metadata.get(id_str, {}))

            if len(ids_out) >= k:
                break

        return ids_out, vecs_out, metas_out

    def query_by_spatial(
        self, position: Dict[str, float], radius_m: float = 50.0
    ) -> Optional[List[str]]:
        """
        Query by spatial proximity using RTree.

        Args:
            position: Position dict with x, y
            radius_m: Search radius

        Returns:
            candidate_ids: List of IDs within bounding box
        """
        if not self.use_spatial_index:
            return None

        x = position.get("x", 0)
        y = position.get("y", 0)

        # Convert radius to coordinate units
        # For real geospatial, use proper projection
        delta = radius_m * 0.00001  # Rough approximation

        bbox = (x - delta, y - delta, x + delta, y + delta)

        hits = list(self.rtree.intersection(bbox, objects=True))

        if not hits:
            return None

        return [h.object for h in hits]

    def get_all_vectors(self) -> np.ndarray:
        """
        Get all stored vectors as numpy array.

        Returns:
            vecs: All vectors [N, dim]
        """
        if self.index.ntotal == 0:
            return np.zeros((0, self.dim), dtype=np.float32)

        if hasattr(self.index, "reconstruct_n"):
            return self.index.reconstruct_n(0, self.index.ntotal)
        else:
            # Reconstruct one by one
            vecs = []
            for i in range(self.index.ntotal):
                if hasattr(self.index, "reconstruct"):
                    vecs.append(self.index.reconstruct(i))
                else:
                    vecs.append(np.zeros(self.dim, dtype=np.float32))
            return (
                np.vstack(vecs) if vecs else np.zeros((0, self.dim), dtype=np.float32)
            )

    def count(self) -> int:
        """Get number of stored vectors."""
        return self.index.ntotal

    def clear(self):
        """Clear all stored data."""
        self.index.reset()
        self.ids.clear()
        self.metadata.clear()
        self.id_to_idx.clear()

        if self.use_spatial_index:
            # Recreate RTree
            p = rtree_index.Property()
            p.dimension = 2
            self.rtree = rtree_index.Index(properties=p)

        self.next_idx = 0
        self._trained = False
        self._training_vecs = []

    def save(self, path: str):
        """
        Save index and metadata to disk.

        Args:
            path: Directory path to save to
        """
        os.makedirs(path, exist_ok=True)

        # Save Faiss index
        faiss.write_index(self.index, os.path.join(path, "faiss.index"))

        # Save metadata
        state = {
            "ids": self.ids,
            "metadata": self.metadata,
            "id_to_idx": self.id_to_idx,
            "next_idx": self.next_idx,
            "dim": self.dim,
            "config": {
                "dim": self.config.dim,
                "index_factory": self.config.index_factory,
                "metric": self.config.metric,
            },
        }
        with open(os.path.join(path, "metadata.json"), "w") as f:
            json.dump(state, f)

    def load(self, path: str):
        """
        Load index and metadata from disk.

        Args:
            path: Directory path to load from
        """
        # Load Faiss index
        self.index = faiss.read_index(os.path.join(path, "faiss.index"))

        # Load metadata
        with open(os.path.join(path, "metadata.json"), "r") as f:
            state = json.load(f)

        self.ids = state["ids"]
        self.metadata = state["metadata"]
        self.id_to_idx = state["id_to_idx"]
        self.next_idx = state["next_idx"]
        self.dim = state["dim"]
        self._trained = True

        # Rebuild RTree
        if self.use_spatial_index:
            p = rtree_index.Property()
            p.dimension = 2
            self.rtree = rtree_index.Index(properties=p)

            for id_str, idx in self.id_to_idx.items():
                meta = self.metadata.get(id_str, {})
                pos = meta.get("position")
                if pos:
                    x, y = pos.get("x", 0), pos.get("y", 0)
                    self.rtree.insert(
                        idx, (x - 1e-6, y - 1e-6, x + 1e-6, y + 1e-6), obj=id_str
                    )
