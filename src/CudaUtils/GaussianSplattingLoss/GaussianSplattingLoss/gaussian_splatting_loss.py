import torch
from GaussianSplattingLoss import _C  # noqa


class _GaussianSplattingLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None, l1_map: torch.Tensor | None,
                dssim_map: torch.Tensor | None) -> torch.Tensor:
        if weight is not None and dssim_map is None:
            # needed for the weight gradient
            dssim_map = torch.empty(input.shape[-2:], dtype=torch.float32, device=input.device)
        losses, partials = _C.forward(input, target, weight, l1_map, dssim_map)
        ctx.save_for_backward(input, target, partials, weight, dssim_map)
        return losses

    @staticmethod
    def backward(ctx, grad_losses: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor | None, None, None]:
        input, target, partials, weight, dssim_map = ctx.saved_tensors
        grad_input, grad_weight = _C.backward(grad_losses, input, target, partials, weight, dssim_map)
        return grad_input, None, grad_weight, None, None


def gaussian_splatting_loss(input: torch.Tensor, target: torch.Tensor, weight: torch.Tensor | None = None,
                            l1_map: torch.Tensor | None = None, dssim_map: torch.Tensor | None = None) -> torch.Tensor:
    """
    Computes the L1 and DSSIM losses, where the SSIM uses an 11x11 Gaussian window (sigma = 1.5) and zero padding. input and
    target are float32 tensors of shape (C, H, W), only input and weight receive gradients. An optional (H, W) weight map
    scales the per-pixel losses, optional (H, W) l1_map and dssim_map receive the per-pixel losses averaged over all
    channels. Returns both losses as a (2,) tensor.
    """
    return _GaussianSplattingLoss.apply(input, target, weight, l1_map, dssim_map)
