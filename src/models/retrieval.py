"""
Retrieval Module for Spatial-RAG World Model

Hybrid retrieval combining spatial filtering and latent KNN search.
Interfaces with memory stores (Qdrant, Faiss) for efficient retrieval.

Architecture: Spatial prefilter + KNN in latent space
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch


class SimpleHybridRetriever:
    """
    Hybrid retrieval API for latent world model.

    Performs spatial filter using stored metadata in memory store,
    then runs KNN on latent embeddings.

    Interface is DB-agnostic: memory_store must implement:
        - query_by_spatial(position, radius_m) -> list of ids
        - knn(query_vec, k, candidate_ids) -> (ids, vecs, metas)

    Args:
        memory_store: Backend memory store instance
        topk: Number of results to retrieve
        use_spatial_filter: Whether to apply spatial prefiltering
        spatial_radius_m: Radius for spatial filter in meters
    """

    def __init__(
        self,
        memory_store: Any,
        topk: int = 8,
        use_spatial_filter: bool = True,
        spatial_radius_m: float = 50.0,
    ):
        self.store = memory_store
        self.topk = topk
        self.use_spatial_filter = use_spatial_filter
        self.spatial_radius_m = spatial_radius_m

    def retrieve(
        self,
        z_query: np.ndarray,
        position: Optional[Dict[str, float]] = None,
        k: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """
        Retrieve similar latent states.

        Args:
            z_query: Query latent vector [z_dim]
            position: Spatial position dict with x, y (and optionally z)
            k: Override for number of results

        Returns:
            retrieved_z: Retrieved latent vectors [K, z_dim]
            metadata: List of metadata dicts for retrieved states
        """
        k = k or self.topk

        # Spatial prefiltering
        candidate_ids = None
        if self.use_spatial_filter and position is not None:
            candidate_ids = self.store.query_by_spatial(
                position, radius_m=self.spatial_radius_m
            )

        # KNN search (optionally restricted to candidates)
        ids, vecs, metas = self.store.knn(z_query, k=k, candidate_ids=candidate_ids)

        if len(vecs) == 0:
            # Return zeros if no results
            return np.zeros((k, len(z_query)), dtype=np.float32), []

        return np.stack(vecs, axis=0), metas

    def retrieve_batch(
        self,
        z_queries: np.ndarray,
        positions: Optional[List[Dict[str, float]]] = None,
        k: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[List[Dict[str, Any]]]]:
        """
        Batch retrieval for multiple queries.

        Args:
            z_queries: Query latent vectors [B, z_dim]
            positions: List of position dicts
            k: Override for number of results

        Returns:
            retrieved_z: Retrieved vectors [B, K, z_dim]
            metadata: Nested list of metadata dicts
        """
        k = k or self.topk
        batch_size = z_queries.shape[0]
        z_dim = z_queries.shape[1]

        all_vecs = []
        all_metas = []

        for i in range(batch_size):
            pos = positions[i] if positions else None
            vecs, metas = self.retrieve(z_queries[i], position=pos, k=k)

            # Pad if needed
            if vecs.shape[0] < k:
                pad = np.zeros((k - vecs.shape[0], z_dim), dtype=np.float32)
                vecs = np.concatenate([vecs, pad], axis=0)

            all_vecs.append(vecs)
            all_metas.append(metas)

        return np.stack(all_vecs, axis=0), all_metas


class TorchRetriever:
    """
    PyTorch-native retriever for in-memory usage during training.

    Stores latents in a GPU tensor and uses torch operations for KNN.
    Suitable for small-medium memory banks that fit in GPU memory.

    Args:
        z_dim: Dimension of latent vectors
        max_size: Maximum number of stored vectors
        device: Torch device
    """

    def __init__(self, z_dim: int = 512, max_size: int = 10000, device: str = "cpu"):
        self.z_dim = z_dim
        self.max_size = max_size
        self.device = torch.device(device)

        # Pre-allocate storage
        self.memory = torch.zeros(max_size, z_dim, device=self.device)
        self.positions = torch.zeros(max_size, 3, device=self.device)  # x, y, z
        self.count = 0
        self.ids = []
        self.metadata: List[Dict[str, Any]] = []

    def add(
        self,
        id_str: str,
        z: torch.Tensor,
        position: Optional[Dict[str, float]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        """
        Add a latent vector to memory.

        Args:
            id_str: Unique identifier
            z: Latent vector [z_dim]
            position: Spatial position dict
            metadata: Additional metadata
        """
        if self.count >= self.max_size:
            # FIFO replacement
            idx = self.count % self.max_size
        else:
            idx = self.count

        self.memory[idx] = z.detach()

        if position:
            self.positions[idx, 0] = position.get("x", 0.0)
            self.positions[idx, 1] = position.get("y", 0.0)
            self.positions[idx, 2] = position.get("z", 0.0)

        if idx < len(self.ids):
            self.ids[idx] = id_str
            self.metadata[idx] = metadata or {}
        else:
            self.ids.append(id_str)
            self.metadata.append(metadata or {})

        self.count = min(self.count + 1, self.max_size)

    def add_batch(
        self,
        ids: List[str],
        z_batch: torch.Tensor,
        positions: Optional[List[Dict[str, float]]] = None,
        metadata: Optional[List[Dict[str, Any]]] = None,
    ):
        """
        Add a batch of latent vectors.

        Args:
            ids: List of unique identifiers
            z_batch: Batch of latent vectors [B, z_dim]
            positions: List of position dicts
            metadata: List of metadata dicts
        """
        for i in range(z_batch.size(0)):
            pos = positions[i] if positions else None
            meta = metadata[i] if metadata else None
            self.add(ids[i], z_batch[i], position=pos, metadata=meta)

    def retrieve(
        self,
        z_query: torch.Tensor,
        k: int = 8,
        position: Optional[Dict[str, float]] = None,
        spatial_radius: Optional[float] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """
        Retrieve nearest latent vectors.

        Args:
            z_query: Query vector [z_dim]
            k: Number of neighbors
            position: Query position for spatial filtering
            spatial_radius: Radius for spatial filter

        Returns:
            retrieved_z: Retrieved vectors [K, z_dim]
            metadata: List of metadata dicts
        """
        if self.count == 0:
            return torch.zeros(k, self.z_dim, device=self.device), []

        # Get active memory subset
        active_memory = self.memory[: self.count]
        active_positions = self.positions[: self.count]

        # Compute cosine similarity
        z_query_norm = z_query / (z_query.norm() + 1e-8)
        memory_norm = active_memory / (active_memory.norm(dim=1, keepdim=True) + 1e-8)
        similarities = torch.matmul(memory_norm, z_query_norm)

        # Apply spatial filter if requested
        if position is not None and spatial_radius is not None:
            query_pos = torch.tensor(
                [position.get("x", 0), position.get("y", 0), position.get("z", 0)],
                device=self.device,
            )
            distances = torch.norm(active_positions - query_pos, dim=1)
            spatial_mask = distances <= spatial_radius
            similarities = (
                similarities * spatial_mask.float() - 1e9 * (~spatial_mask).float()
            )

        # Get top-k
        k_actual = min(k, self.count)
        topk_vals, topk_idx = torch.topk(similarities, k_actual)

        retrieved_z = active_memory[topk_idx]
        retrieved_meta = [self.metadata[i.item()] for i in topk_idx]

        # Pad if needed
        if k_actual < k:
            pad = torch.zeros(k - k_actual, self.z_dim, device=self.device)
            retrieved_z = torch.cat([retrieved_z, pad], dim=0)

        return retrieved_z, retrieved_meta

    def retrieve_batch(
        self,
        z_queries: torch.Tensor,
        k: int = 8,
        positions: Optional[List[Dict[str, float]]] = None,
        spatial_radius: Optional[float] = None,
    ) -> Tuple[torch.Tensor, List[List[Dict[str, Any]]]]:
        """
        Batch retrieval.

        Args:
            z_queries: Query vectors [B, z_dim]
            k: Number of neighbors per query
            positions: List of query positions
            spatial_radius: Radius for spatial filter

        Returns:
            retrieved_z: Retrieved vectors [B, K, z_dim]
            metadata: Nested list of metadata dicts
        """
        batch_size = z_queries.size(0)

        all_z = []
        all_meta = []

        for i in range(batch_size):
            pos = positions[i] if positions else None
            z, meta = self.retrieve(
                z_queries[i], k=k, position=pos, spatial_radius=spatial_radius
            )
            all_z.append(z)
            all_meta.append(meta)

        return torch.stack(all_z, dim=0), all_meta

    def clear(self):
        """Clear all stored memories."""
        self.memory.zero_()
        self.positions.zero_()
        self.count = 0
        self.ids.clear()
        self.metadata.clear()


def compute_retrieved_vectors_faiss(
    z_batch: np.ndarray, faiss_index, stored_vecs: np.ndarray, k: int = 4
) -> np.ndarray:
    """
    Utility function for Faiss-based retrieval.

    Args:
        z_batch: Query vectors [B, z_dim]
        faiss_index: Faiss index object
        stored_vecs: All stored vectors [N, z_dim]
        k: Number of neighbors

    Returns:
        retrieved: Retrieved vectors [B, K, z_dim]
    """
    import faiss

    # Normalize for cosine similarity
    z_normalized = z_batch.astype("float32").copy()
    faiss.normalize_L2(z_normalized)

    # Search
    D, I = faiss_index.search(z_normalized, k)

    # Gather results
    retrieved = []
    for row in I:
        vecs = stored_vecs[row]
        retrieved.append(vecs)

    return np.stack(retrieved, axis=0)
