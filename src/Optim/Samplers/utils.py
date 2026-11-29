"""Samplers/utils.py: Utilities for image and ray sampling routines."""

import torch

import Framework


class SequentialSampler:
    def __init__(self, num_elements: int, device: torch.device | str | None = None) -> None:
        self.num_elements = num_elements
        self.indices = torch.arange(self.num_elements, device=device)
        self.reset()

    def shuffle(self) -> None:
        pass

    def reset(self) -> None:
        self.current_id = 0
        self.shuffle()

    def get(self, num_samples: int) -> torch.Tensor:
        if num_samples > self.num_elements:
            raise Framework.SamplerError(f"cannot draw {num_samples} samples from {self.num_elements} elements")
        if self.current_id + num_samples > self.num_elements:
            self.reset()
        samples = self.indices[self.current_id:self.current_id + num_samples]
        self.current_id += num_samples
        return samples


class RandomSequentialSampler(SequentialSampler):

    def shuffle(self) -> None:
        self.indices = self.indices[torch.randperm(self.num_elements, device=self.indices.device)]


class TemporallyStratifiedSampler:
    """Draws from n_strata contiguous time ranges in turn, so any n_strata consecutive samples have distinct timestamps."""

    def __init__(self, timestamps: list[float], n_strata: int) -> None:
        unique_timestamps, inverse = torch.unique(torch.tensor(timestamps, dtype=torch.float64, device='cpu'), return_inverse=True)
        if n_strata > unique_timestamps.shape[0]:
            raise Framework.SamplerError(f'cannot draw {n_strata} distinct timestamps from {unique_timestamps.shape[0]}')
        stratum_ids = (inverse * n_strata // unique_timestamps.shape[0]).tolist()
        self.strata = [[index for index, stratum_id in enumerate(stratum_ids) if stratum_id == stratum] for stratum in range(n_strata)]
        self.pending = [[] for _ in range(n_strata)]
        self.current_stratum = 0

    def get(self, num_samples: int) -> torch.Tensor:
        samples = []
        for _ in range(num_samples):
            stratum, pending = self.strata[self.current_stratum], self.pending[self.current_stratum]
            if not pending:
                pending += [stratum[i] for i in torch.randperm(len(stratum), device='cpu').tolist()]
            samples.append(pending.pop())
            self.current_stratum = (self.current_stratum + 1) % len(self.strata)
        return torch.tensor(samples, device='cpu')


class DistinctTimestampSampler:
    """Draws in random order like RandomSequentialSampler, deferring elements whose timestamp already occurs in the current batch."""

    def __init__(self, timestamps: list[float], batch_size: int) -> None:
        unique_timestamps, inverse = torch.unique(torch.tensor(timestamps, dtype=torch.float64, device='cpu'), return_inverse=True)
        if batch_size > unique_timestamps.shape[0]:
            raise Framework.SamplerError(f'cannot draw {batch_size} distinct timestamps from {unique_timestamps.shape[0]}')
        self.timestamp_ids = inverse.tolist()
        self.batch_size = batch_size
        self.pending = []
        self.batch_timestamp_ids = set()

    def get(self, num_samples: int) -> torch.Tensor:
        samples = []
        for _ in range(num_samples):
            if len(self.batch_timestamp_ids) == self.batch_size:
                self.batch_timestamp_ids.clear()
            position = 0
            while True:
                if position == len(self.pending):
                    self.pending += torch.randperm(len(self.timestamp_ids), device='cpu').tolist()
                if self.timestamp_ids[self.pending[position]] not in self.batch_timestamp_ids:
                    break
                position += 1
            index = self.pending.pop(position)
            self.batch_timestamp_ids.add(self.timestamp_ids[index])
            samples.append(index)
        return torch.tensor(samples, device='cpu')


class IncrementalSequentialSampler:

    def __init__(self, num_elements: int, device: torch.device | str | None = None) -> None:
        self.num_elements = num_elements
        self.current_size = 0
        self.indices = torch.arange(self.num_elements, device=device)
        self.reset()

    def reset(self) -> None:
        self.current_size = min(self.current_size + 1, self.num_elements)
        self.current_indices = self.indices[:self.current_size]
        self.current_id = 0

    def get(self, num_samples: int) -> torch.Tensor:
        if num_samples > self.current_size:
            raise Framework.SamplerError(f'cannot draw {num_samples} samples from {self.current_size} elements')
        if self.current_id + num_samples > self.current_size:
            self.reset()
        samples = self.current_indices[self.current_id:self.current_id + num_samples]
        self.current_id += num_samples
        return samples
