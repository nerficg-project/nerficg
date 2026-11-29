import torch
from OpticalFlowColorization import _C  # noqa

def colorize_optical_flow(
    flow: torch.Tensor,
    max_magnitude: float | None = None,
    mask: torch.Tensor | None = None,
    exponent: float = 1.0,
) -> torch.Tensor:
    """Colors a 2xHxW or HxWx2 optical flow with the Middlebury color wheel, returning a 3xHxW or HxWx3 image. The saturation is
    (magnitude / max_magnitude)^exponent, where max_magnitude defaults to the maximum over pixels with mask > 0.99."""
    return _C.colorize_optical_flow(flow, max_magnitude, mask, exponent)
