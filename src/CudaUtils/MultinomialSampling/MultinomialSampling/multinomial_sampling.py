import torch
from MultinomialSampling import _C  # noqa

def multinomial(weights: torch.Tensor, n_samples: int) -> torch.Tensor:
    """Samples indices with replacement like torch.multinomial, but for any number of categories and never drawing zero-weight ones."""
    return _C.multinomial(weights, n_samples)
