"""
Optim/metric_utils.py: Image quality metrics for scripts/generate_tables.py.
Every metric function takes (image, gt, mask) with CHW images and a 1HW mask (or None) on the GPU and returns a float.
"""

from pathlib import Path
from statistics import mean
from typing import Callable, NamedTuple

import torch
import torchmetrics
from torchmetrics.functional.image.dists import DISTSNetwork
import lpips

import Framework
from Logging import Logger
from Datasets.utils import load_images, list_sorted_files
from Thirdparty.FLIP import LDRFLIPLoss
import Thirdparty.MILO


def compute_PSNR(image: torch.Tensor, gt: torch.Tensor, _) -> float:
    return torchmetrics.functional.image.peak_signal_noise_ratio(image, gt, data_range=1.0).item()


def compute_SSIM(image: torch.Tensor, gt: torch.Tensor, _) -> float:
    return torchmetrics.functional.image.structural_similarity_index_measure(image[None], gt[None], data_range=1.0).item()


def compute_MS_SSIM(image: torch.Tensor, gt: torch.Tensor, _) -> float:
    return torchmetrics.functional.image.multiscale_structural_similarity_index_measure(image[None], gt[None], data_range=1.0).item()


def compute_mPSNR(image: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
    """PSNR over the masked pixels (DyCheck protocol)."""
    mask = mask.expand_as(image)
    return (-10.0 * torch.log10(((image - gt) ** 2 * mask).sum() / mask.sum())).item()


class mSSIM:
    """Masked SSIM of the DyCheck protocol: partial-convolution blur, map averaged over the full image."""

    def __init__(self, filter_size: int = 11, filter_sigma: float = 1.5, k1: float = 0.01, k2: float = 0.03) -> None:
        self.c1 = k1 ** 2
        self.c2 = k2 ** 2
        kernel = torch.exp(-0.5 * ((torch.arange(filter_size, dtype=torch.float32) - filter_size // 2) / filter_sigma) ** 2)
        kernel /= kernel.sum()
        self.kernel_x = kernel.view(1, 1, 1, filter_size).cuda()
        self.kernel_y = kernel.view(1, 1, filter_size, 1).cuda()

    @staticmethod
    def partial_blur_1d(z: torch.Tensor, mask: torch.Tensor, kernel: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        ones = torch.ones_like(kernel)
        z_blurred = torch.nn.functional.conv2d(z * mask, kernel.repeat(z.shape[1], 1, 1, 1), groups=z.shape[1])
        mask_blurred = torch.nn.functional.conv2d(mask, ones)
        valid = mask_blurred != 0
        return torch.where(valid, z_blurred * ones.sum() / mask_blurred, 0.0), valid.float()

    def blur(self, z: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.partial_blur_1d(*self.partial_blur_1d(z, mask, self.kernel_x), self.kernel_y)[0]

    def __call__(self, image: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
        image, gt, mask = image[None], gt[None], mask[None]
        mu0 = self.blur(image, mask)
        mu1 = self.blur(gt, mask)
        sigma00 = (self.blur(image ** 2, mask) - mu0 ** 2).clamp(min=0.0)
        sigma11 = (self.blur(gt ** 2, mask) - mu1 ** 2).clamp(min=0.0)
        sigma01 = self.blur(image * gt, mask) - mu0 * mu1
        sigma01 = torch.sign(sigma01) * torch.minimum(torch.sqrt(sigma00 * sigma11), sigma01.abs())
        numerator = (2 * mu0 * mu1 + self.c1) * (2 * sigma01 + self.c2)
        denominator = (mu0 ** 2 + mu1 ** 2 + self.c1) * (sigma00 + sigma11 + self.c2)
        return (numerator / denominator).mean().item()


class mLPIPS:
    """Spatial LPIPS (AlexNet) on the masked images, averaged over the masked pixels (DyCheck protocol)."""

    def __init__(self) -> None:
        self.model = lpips.LPIPS(net='alex', spatial=True, verbose=False).cuda().eval()

    def __call__(self, image: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> float:
        lpips_map = self.model(image[None] * mask, gt[None] * mask, normalize=True)[0]
        return ((lpips_map * mask).sum() / mask.sum()).item()


class LPIPS:
    """torchmetrics LPIPS with the network built once."""

    def __init__(self, net_type: str) -> None:
        self.model = torchmetrics.image.lpip.LearnedPerceptualImagePatchSimilarity(net_type=net_type, normalize=True).cuda()

    def __call__(self, image: torch.Tensor, gt: torch.Tensor, _) -> float:
        return self.model(image[None], gt[None]).item()


class FLIP:
    """LDR FLIP, averaged over the masked pixels if a mask is given."""

    def __init__(self) -> None:
        self.model = LDRFLIPLoss().cuda().eval()

    def __call__(self, image: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None) -> float:
        return self.model(image[None], gt[None], mask=mask[None] if mask is not None else None).item()


class DISTS:
    """DISTS with the network built once (torchmetrics rebuilds it on every call)."""

    def __init__(self) -> None:
        self.model = DISTSNetwork().cuda().eval()

    def __call__(self, image: torch.Tensor, gt: torch.Tensor, _) -> float:
        return self.model(image[None], gt[None]).mean().item()


class MILO:
    """Mean opinion score predicted by MILO (0 to 5, higher is better)."""

    def __init__(self) -> None:
        self.model = Thirdparty.MILO.MILO().cuda().eval()

    def __call__(self, image: torch.Tensor, gt: torch.Tensor, _) -> float:
        return self.model.MOS_score(image[None], gt[None]).item()


class Metric(NamedTuple):
    """A metric selectable in the table configs."""
    build: Callable[[], Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None], float]]  # builds the metric function
    precision: int  # decimals in the tables
    requires_mask: bool
    higher_is_better: bool

    def format(self, value: float | None) -> str:
        return '--' if value is None else f'{value:.{self.precision}f}'


# available metrics, add new metrics here to make them accessible via the table configs
known_metrics: dict[str, Metric] = {
    'PSNR': Metric(lambda: compute_PSNR, 2, False, True),
    'SSIM': Metric(lambda: compute_SSIM, 3, False, True),
    'MS-SSIM': Metric(lambda: compute_MS_SSIM, 3, False, True),
    'LPIPS_vgg': Metric(lambda: LPIPS('vgg'), 3, False, False),
    'LPIPS_alex': Metric(lambda: LPIPS('alex'), 3, False, False),
    'LPIPS_squeeze': Metric(lambda: LPIPS('squeeze'), 3, False, False),
    'FLIP': Metric(FLIP, 3, False, False),
    'DISTS': Metric(DISTS, 3, False, False),
    'MILO': Metric(MILO, 3, False, True),
    'mPSNR': Metric(lambda: compute_mPSNR, 2, True, True),
    'mSSIM': Metric(mSSIM, 3, True, True),
    'mLPIPS': Metric(mLPIPS, 3, True, False),
    'mFLIP': Metric(FLIP, 3, True, False),
}


def load_image_directory(path: Path, desc: str) -> list[torch.Tensor]:
    """Loads all images in a directory, sorted by name."""
    filenames = [name for name in list_sorted_files(path) if name.lower().endswith(('.png', '.jpg', '.jpeg'))]
    return load_images([str(path / name) for name in filenames], scale_factor=None, num_threads=4, desc=desc)[0]


class MetricEvaluator:
    """Computes a set of metrics for the images of multiple methods on a scene."""

    def __init__(self, metric_names: list[str]) -> None:
        self.metrics = [known_metrics[metric_name] for metric_name in metric_names]
        self.functions = [metric.build() for metric in self.metrics]

    @torch.no_grad()
    def evaluate_scene(self, scene_path: Path, method_names: list[str]) -> dict[str, list[float | None]]:
        """Returns the per-metric means over all images of the scene for each method (None if not available)."""
        gt_images = load_image_directory(scene_path / 'gt', desc='loading reference images')
        masks = [None] * len(gt_images)
        if (scene_path / '_mask').exists():
            masks = [mask[:1] for mask in load_image_directory(scene_path / '_mask', desc='loading masks')]
        elif any(metric.requires_mask for metric in self.metrics):
            Logger.log_warning(f'no masks found for scene {scene_path.name} -> masked metrics are left empty')
        results = {}
        for method_name in method_names:
            method_path = scene_path / method_name
            if not method_path.exists():
                Logger.log_warning(f'no results available for method {method_name} on scene {scene_path.name} -> left empty')
                results[method_name] = [None] * len(self.metrics)
                continue
            images = load_image_directory(method_path, desc=f'loading {method_name} images')
            if len(images) != len(gt_images):
                raise Framework.MetricsError(f'{method_path} contains {len(images)} images, but {len(gt_images)} reference images were found')
            values = [[] for _ in self.metrics]
            for image, gt, mask in Logger.log_progress(zip(images, gt_images, masks), total=len(images), desc=f'computing {method_name} metrics', leave=False):
                image, gt, mask = image.cuda(), gt.cuda(), mask.cuda() if mask is not None else None
                for metric, function, metric_values in zip(self.metrics, self.functions, values):
                    if not metric.requires_mask:
                        metric_values.append(function(image, gt, None))
                    elif mask is not None and mask.any():  # images with an empty mask do not count towards masked metrics
                        metric_values.append(function(image, gt, mask))
            results[method_name] = [mean(metric_values) if metric_values else None for metric_values in values]
        return results
