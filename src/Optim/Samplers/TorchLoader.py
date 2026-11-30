"""Samplers/TorchLoader.py: Iterators over training batches or ordered views, loading the image data in torch DataLoader workers.
This module must not import any method: spawned workers import everything the pickled dataset references, and importing a
method package initializes CUDA."""

import os
import sys
from copy import copy
from dataclasses import replace
from typing import Iterator

import torch

import Framework
from Datasets.Base import BaseDataset
from Datasets.utils import View
from Optim.Samplers.DatasetSamplers import DatasetSampler


class TorchDataset(torch.utils.data.Dataset):
    """Loads the image data of a view inside a DataLoader worker."""

    def __init__(self, views: list[View], fields: list[str]) -> None:
        self.views = views
        self.fields = fields

    def __getitem__(self, index: int) -> View:
        # load into a copy, so the views of the worker stay unloaded
        view = copy(self.views[index])
        for field in self.fields:
            image_data = replace(getattr(view, f'_{field}'))
            image_data.prefetch(to_default_device=False)
            setattr(view, f'_{field}', image_data)
        return view

    def __len__(self) -> int:
        return len(self.views)


class DatasetSamplerIds(torch.utils.data.Sampler):
    """Endless stream of view ids drawn from a DatasetSampler."""

    def __init__(self, sampler: DatasetSampler) -> None:
        self.sampler = sampler

    def __iter__(self) -> Iterator[int]:
        while True:
            yield self.sampler.id_sampler.get(num_samples=1).item()


def identity_collate(batch: list[View]) -> list[View]:
    """Keeps the batch as a list of views (must be a module-level function to be picklable)."""
    return batch


def get_batch_iterator(sampler: DatasetSampler, dataset: BaseDataset, batch_size: int) -> Iterator[list[View]]:
    """Endless iterator over batches of views for preloaded training data."""
    while True:
        yield [sampler.get(dataset=dataset)['view'] for _ in range(batch_size)]


def get_torch_dataloader(views: list[View], sampler: DatasetSampler, fields: list[str], batch_size: int) -> Iterator[list[View]]:
    """Endless iterator over batches of views whose image data is loaded by DataLoader workers (all fields if none are given)."""
    fields = [field for field in views[0].available_image_data if not fields or field in fields]
    # spawned workers (framework default) re-import the main script one after another (~2 s each), forked ones start in about a
    # second; forking after the CUDA setup is safe because the workers never touch CUDA
    torch_loader = torch.utils.data.DataLoader(
        TorchDataset(views, fields),
        batch_size=batch_size,
        sampler=DatasetSamplerIds(sampler),
        num_workers=max(1, (os.cpu_count() or 1) // 2),
        collate_fn=identity_collate,
        drop_last=True,
        persistent_workers=True,
        prefetch_factor=4,
        multiprocessing_context='fork' if sys.platform == 'linux' else None,
    )
    return iter(torch_loader)


def get_ordered_dataloader(views: list[View], fields: list[str]) -> Iterator[View]:
    """Iterator over the views in order whose image data of the given fields is loaded by DataLoader workers."""
    return iter(torch.utils.data.DataLoader(
        TorchDataset(views, fields),
        batch_size=None,
        num_workers=max(1, (os.cpu_count() or 1) // 2),
        prefetch_factor=4,
        multiprocessing_context='fork' if sys.platform == 'linux' else None,
        generator=torch.Generator(Framework.config.GLOBAL.DEFAULT_DEVICE),  # the workers' base seed must not advance the global generator
    ))
