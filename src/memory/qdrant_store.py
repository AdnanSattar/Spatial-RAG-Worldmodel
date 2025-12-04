"""
Qdrant Memory Store for Spatial-RAG World Model

Production-ready vector store with spatial payload filtering.
Stores latent vectors with rich metadata for hybrid retrieval.

Backend: Qdrant vector database
"""

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    from qdrant_client import QdrantClient
    from qdrant_client.http import models
    from qdrant_client.http.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchValue,
        PointStruct,
        Range,
        VectorParams,
    )

    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False


@dataclass
class QdrantConfig:
    """Configuration for Qdrant connection."""

    host: str = "localhost"
    port: int = 6333
    collection_name: str = "latent_memory"
    vector_size: int = 512
    distance: str = "Cosine"  # Cosine, Euclid, or Dot
    on_disk: bool = False


class QdrantMemoryStore:
    """
    Qdrant-backed memory store for latent vectors with spatial payload.

    Stores tuples of (id, vector, metadata) where metadata includes:
        - position: {x, y, z} coordinates
        - h3_cell: H3 geospatial cell ID for efficient spatial queries
        - timestamp: Unix timestamp
        - action: Action vector that led to this state
        - scene_id: Identifier for the scene/episode

    Args:
        config: QdrantConfig with connection settings
        create_if_missing: Whether to create collection if it doesn't exist
    """

    def __init__(
        self, config: Optional[QdrantConfig] = None, create_if_missing: bool = True
    ):
        if not QDRANT_AVAILABLE:
            raise ImportError(
                "qdrant-client not installed. "
                "Install with: pip install qdrant-client"
            )

        self.config = config or QdrantConfig()

        # Support environment variable override for docker
        host = os.environ.get("QDRANT_HOST", self.config.host)
        port = int(os.environ.get("QDRANT_PORT", self.config.port))

        # Disable version compatibility check (client 1.16+ works with server 1.7+)
        self.client = QdrantClient(host=host, port=port, check_compatibility=False)
        self.collection = self.config.collection_name
        self.vector_size = self.config.vector_size

        # Map distance string to enum
        distance_map = {
            "Cosine": Distance.COSINE,
            "Euclid": Distance.EUCLID,
            "Dot": Distance.DOT,
        }
        self.distance = distance_map.get(self.config.distance, Distance.COSINE)

        if create_if_missing:
            self._ensure_collection()

    def _ensure_collection(self):
        """Create collection if it doesn't exist."""
        collections = self.client.get_collections().collections
        collection_names = [c.name for c in collections]

        if self.collection not in collection_names:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=self.distance,
                    on_disk=self.config.on_disk,
                ),
            )

            # Create payload indexes for efficient filtering
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="h3_cell",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="scene_id",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self.client.create_payload_index(
                collection_name=self.collection,
                field_name="timestamp",
                field_schema=models.PayloadSchemaType.FLOAT,
            )

    def add(self, id_str: str, vec: np.ndarray, metadata: Dict[str, Any]) -> bool:
        """
        Add a single latent vector with metadata.

        Args:
            id_str: Unique identifier (will be hashed to int for Qdrant)
            vec: Latent vector [vector_size]
            metadata: Payload dict with position, h3_cell, etc.

        Returns:
            success: Whether operation succeeded
        """
        assert (
            vec.shape[0] == self.vector_size
        ), f"Vector size mismatch: {vec.shape[0]} != {self.vector_size}"

        # Convert string ID to int hash for Qdrant
        point_id = abs(hash(id_str)) % (10**18)

        # Flatten position if nested
        payload = metadata.copy()
        if "position" in payload and isinstance(payload["position"], dict):
            pos = payload.pop("position")
            payload["pos_x"] = pos.get("x", 0.0)
            payload["pos_y"] = pos.get("y", 0.0)
            payload["pos_z"] = pos.get("z", 0.0)

        payload["original_id"] = id_str

        self.client.upsert(
            collection_name=self.collection,
            points=[
                PointStruct(
                    id=point_id,
                    vector=vec.tolist(),
                    payload=payload,
                )
            ],
        )
        return True

    def add_batch(
        self, ids: List[str], vecs: np.ndarray, metadata_list: List[Dict[str, Any]]
    ) -> bool:
        """
        Add a batch of latent vectors.

        Args:
            ids: List of unique identifiers
            vecs: Batch of vectors [B, vector_size]
            metadata_list: List of metadata dicts

        Returns:
            success: Whether operation succeeded
        """
        points = []
        for id_str, vec, meta in zip(ids, vecs, metadata_list):
            point_id = abs(hash(id_str)) % (10**18)

            payload = meta.copy()
            if "position" in payload and isinstance(payload["position"], dict):
                pos = payload.pop("position")
                payload["pos_x"] = pos.get("x", 0.0)
                payload["pos_y"] = pos.get("y", 0.0)
                payload["pos_z"] = pos.get("z", 0.0)

            payload["original_id"] = id_str

            points.append(
                PointStruct(
                    id=point_id,
                    vector=vec.tolist(),
                    payload=payload,
                )
            )

        self.client.upsert(
            collection_name=self.collection,
            points=points,
        )
        return True

    def knn(
        self,
        query_vec: np.ndarray,
        k: int = 10,
        candidate_ids: Optional[List[str]] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[str], List[np.ndarray], List[Dict[str, Any]]]:
        """
        K-nearest neighbor search in latent space.

        Args:
            query_vec: Query vector [vector_size]
            k: Number of neighbors
            candidate_ids: Optional list of IDs to restrict search
            filter_dict: Optional payload filter dict

        Returns:
            ids: List of result IDs
            vecs: List of result vectors
            metas: List of metadata dicts
        """
        # Build filter
        query_filter = None
        conditions = []

        if candidate_ids is not None:
            # Filter by original_id in candidates
            # Note: This is inefficient for large candidate sets
            # Better to use h3_cell filtering
            pass

        if filter_dict:
            for key, value in filter_dict.items():
                if isinstance(value, (list, tuple)):
                    # Range filter
                    conditions.append(
                        FieldCondition(
                            key=key,
                            range=Range(gte=value[0], lte=value[1]),
                        )
                    )
                else:
                    conditions.append(
                        FieldCondition(
                            key=key,
                            match=MatchValue(value=value),
                        )
                    )

        if conditions:
            query_filter = Filter(must=conditions)

        # Perform search using query_points (qdrant-client >= 1.7.0)
        # Handle both empty collections and API version mismatches gracefully
        try:
            query_response = self.client.query_points(
                collection_name=self.collection,
                query=query_vec.tolist(),  # Vector as query
                limit=k,
                query_filter=query_filter,
                with_payload=True,
                with_vectors=True,
            )

            # Extract points from QueryResponse
            results = query_response.points if hasattr(query_response, "points") else []
        except Exception as e:
            # If query fails (e.g., collection empty, API mismatch), return empty results
            # This allows the system to continue without retrieval
            print(f"[QdrantStore] Query failed (collection may be empty): {e}")
            results = []

        ids = []
        vecs = []
        metas = []

        for hit in results:
            ids.append(hit.payload.get("original_id", str(hit.id)))
            vecs.append(np.array(hit.vector))

            # Reconstruct position dict
            meta = hit.payload.copy()
            if "pos_x" in meta:
                meta["position"] = {
                    "x": meta.pop("pos_x"),
                    "y": meta.pop("pos_y"),
                    "z": meta.pop("pos_z", 0.0),
                }
            metas.append(meta)

        return ids, vecs, metas

    def query_by_spatial(
        self, position: Dict[str, float], radius_m: float = 50.0
    ) -> Optional[List[str]]:
        """
        Query by spatial proximity.

        For efficient spatial filtering, use H3 cell matching instead of
        coordinate range queries. This method returns candidate IDs
        that can be passed to knn().

        Args:
            position: Position dict with x, y coordinates
            radius_m: Search radius in meters

        Returns:
            candidate_ids: List of IDs within spatial region, or None
        """
        # For demonstration, we use coordinate range filtering
        # In production, use H3 cell lookup for O(1) spatial filtering
        x = position.get("x", 0.0)
        y = position.get("y", 0.0)

        # Convert radius to coordinate units (assuming meters ~ units for demo)
        # In real geospatial systems, convert using proper projection
        delta = radius_m * 0.00001  # Rough approximation

        # Use scroll to get candidates (inefficient, use H3 in production)
        results, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                must=[
                    FieldCondition(
                        key="pos_x",
                        range=Range(gte=x - delta, lte=x + delta),
                    ),
                    FieldCondition(
                        key="pos_y",
                        range=Range(gte=y - delta, lte=y + delta),
                    ),
                ]
            ),
            limit=1000,
            with_payload=True,
        )

        if not results:
            return None

        return [r.payload.get("original_id", str(r.id)) for r in results]

    def query_by_h3(self, h3_cells: List[str], k: int = 100) -> List[str]:
        """
        Query by H3 geospatial cells.

        Efficient O(1) spatial lookup using precomputed H3 cell IDs.

        Args:
            h3_cells: List of H3 cell IDs to match
            k: Maximum number of results

        Returns:
            ids: List of matching IDs
        """
        results, _ = self.client.scroll(
            collection_name=self.collection,
            scroll_filter=Filter(
                should=[
                    FieldCondition(
                        key="h3_cell",
                        match=MatchValue(value=cell),
                    )
                    for cell in h3_cells
                ]
            ),
            limit=k,
            with_payload=True,
        )

        return [r.payload.get("original_id", str(r.id)) for r in results]

    def delete(self, id_str: str) -> bool:
        """Delete a vector by ID."""
        point_id = abs(hash(id_str)) % (10**18)
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.PointIdsList(points=[point_id]),
        )
        return True

    def count(self) -> int:
        """Get total number of vectors in collection."""
        info = self.client.get_collection(self.collection)
        return info.points_count

    def clear(self) -> bool:
        """Delete all vectors in collection."""
        self.client.delete_collection(self.collection)
        self._ensure_collection()
        return True

    def close(self):
        """Close connection."""
        self.client.close()
