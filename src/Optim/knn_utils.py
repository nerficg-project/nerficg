"""Optim/knn_utils.py: K nearest neighbor utilities."""

import torch

from CudaUtils.KNN3D import knn


def compute_knn_distances(points: torch.Tensor, n_neighbors: int) -> torch.Tensor:
    """Return Euclidean distances to k nearest neighbors (excluding the point itself), shape [N, k]."""
    squared_knn_distances, _ = knn(points.float().cuda().contiguous(), n_neighbors)
    return squared_knn_distances.sqrt().to(device=points.device, dtype=points.dtype)

def compute_root_mean_squared_knn_distances(points: torch.Tensor, k: int = 3, eps: float = 1e-7) -> torch.Tensor:
    """
    Return per-point RMS distance to k nearest neighbors, shape [N].
    Defaults match the implementation used by the original 3DGS implementation, the initial use case for this function.
    """
    squared_knn_distances, _ = knn(points.float().cuda().contiguous(), k)
    return squared_knn_distances.mean(dim=-1).clamp_min(eps).sqrt().to(device=points.device, dtype=points.dtype)
