import torch
from KNN3D import _C  # noqa

def knn(points: torch.Tensor, k: int, queries: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact k nearest neighbors (k <= 32) among points for each query. Without queries, every point is queried and excluded
    from its own neighbors. Returns squared distances in ascending order and neighbor indices, both of shape (M, k).
    """
    return _C.knn(points, queries, k)
