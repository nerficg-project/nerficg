#! /usr/bin/env python3

"""
generate_tables.py: Computes and tabulates image quality metrics for multiple methods on the scenes of a dataset.
Metrics, scenes, and methods are read from dataset_dir/config.yaml (a default config is written if it does not exist)
and appear in the tables in that order. Methods listed under UNRANKED (e.g., reference results) are shown above the
ranked methods and are not colored. Images are matched by sorted file name and need the resolution of the reference
images. Masked metrics (see known_metrics in Optim/metric_utils.py) require masks in a '_mask' directory. Results are
written to dataset_dir/metrics.txt and dataset_dir/latex_tables.txt.
With --multiple_datasets, every subdirectory of root_dir containing scenes is processed as a dataset with its own config,
and a table with the per-dataset averages of the metrics shared by all configs is written to
root_dir/latex_tables_aggregated.txt.

dataset_dir                       root_dir (--multiple_datasets)
|-- scene0                        |-- dataset0
|   |-- gt                        |   |-- scene0
|   |   |-- image0.png            |   |-- ...
|   |   `-- ...                   |   `-- config.yaml
|   |-- method0                   |-- dataset1
|   |   |-- image0.png            |   `-- ...
|   |   `-- ...                   `-- ...
|   `-- _mask (optional)
|       |-- image0.png
|       `-- ...
|-- scene1
|   `-- ...
`-- config.yaml
"""

import warnings
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from typing import Any

import torch
from tabulate import tabulate
import yaml

import utils
with utils.DiscoverSourcePath():
    import Framework
    from Logging import Logger
    from Datasets.utils import list_sorted_directories
    from Optim.metric_utils import MetricEvaluator, known_metrics
    from Optim.latex_eval import build_latex_aggregated_table, build_latex_table, build_latex_tabular, escape_latex, rank_and_color


def list_scenes(dataset_dir: Path) -> list[str]:
    """Returns all scenes (directories with reference images) of a dataset directory."""
    return [name for name in list_sorted_directories(dataset_dir) if (dataset_dir / name / 'gt').exists()]


def load_config(dataset_dir: Path) -> dict[str, Any]:
    """Loads the config file of a dataset, writing a default config listing all scenes and methods if it does not exist."""
    config_path = dataset_dir / 'config.yaml'
    if not config_path.exists():
        Logger.log_info(f'writing default config file to {config_path}')
        scene_names = list_scenes(dataset_dir)
        config = {
            'METRICS': ['PSNR', 'SSIM', 'LPIPS_vgg'],
            'SCENES': scene_names,
            'METHODS': list(dict.fromkeys(
                name
                for scene_name in scene_names
                for name in list_sorted_directories(dataset_dir / scene_name)
                if name != 'gt' and not name.startswith('_')
            )),
            'UNRANKED': [],
        }
        with open(config_path, 'w') as f:
            yaml.dump(config, f, sort_keys=False)
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_latex_rows(table: dict[str, list[str]], method_names: list[str]) -> list[list[str]]:
    """Returns the rows of the given methods, in the given order."""
    return [[escape_latex(method_name)] + table[method_name] for method_name in method_names]


def process_dataset(dataset_dir: Path, config: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """Writes the tables of a dataset and returns the per-method averages of each metric (None if not available)."""
    metric_names = config['METRICS']
    scene_names = config['SCENES']
    method_names = config['METHODS']
    unranked_method_names = config.get('UNRANKED', [])
    all_method_names = list(dict.fromkeys(unranked_method_names + method_names))
    metrics = [known_metrics[metric_name] for metric_name in metric_names]
    # compute metrics, values[method_name][j] holds the values of metric j on all scenes followed by their average
    # (None if not available, the average only if all scenes are available)
    evaluator = MetricEvaluator(metric_names)
    values = {method_name: [[] for _ in metrics] for method_name in all_method_names}
    for scene_name in scene_names:
        Logger.log_info(f'processing scene {dataset_dir.name}/{scene_name}')
        for method_name, scene_values in evaluator.evaluate_scene(dataset_dir / scene_name, all_method_names).items():
            for metric_values, value in zip(values[method_name], scene_values):
                metric_values.append(value)
    for method_values in values.values():
        for metric_values in method_values:
            metric_values.append(None if None in metric_values else mean(metric_values))
    # tables[metric_name][method_name] holds the formatted values and average
    tables = {
        metric_name: {method_name: [metric.format(value) for value in values[method_name][metric_index]] for method_name in all_method_names}
        for metric_index, (metric_name, metric) in enumerate(zip(metric_names, metrics))
    }
    with open(dataset_dir / 'metrics.txt', 'w') as f:
        f.write('\n\n'.join(
            f'{metric_name}\n' + tabulate(
                [[method_name] + row for method_name, row in table.items()],
                ['Method'] + scene_names + ['Average'],
                colalign=['left'] + ['center'] * (len(scene_names) + 1),
                disable_numparse=True,
            )
            for metric_name, table in tables.items()
        ) + '\n')
    with open(dataset_dir / 'latex_tables.txt', 'w') as f:
        f.write(build_latex_table(
            tabulars=[
                build_latex_tabular(
                    table=rank_and_color(get_latex_rows(tables[metric_name], method_names), [metric.higher_is_better] * (len(scene_names) + 1)),
                    unranked=get_latex_rows(tables[metric_name], unranked_method_names),
                    metric_name=metric_name,
                    higher_is_better=metric.higher_is_better,
                    dataset_name=dataset_dir.name,
                    scene_names=scene_names,
                )
                for metric_name, metric in zip(metric_names, metrics)
            ],
            dataset_name=dataset_dir.name,
        ) + '\n')
    Logger.log_info(f'tables written to {dataset_dir}')
    return {
        method_name: {metric_name: metric_values[-1] for metric_name, metric_values in zip(metric_names, values[method_name])}
        for method_name in all_method_names
    }


def write_aggregated_table(root_dir: Path, configs: dict[Path, dict[str, Any]], averages: dict[Path, dict[str, dict[str, float | None]]]) -> None:
    """Writes a table with the per-dataset averages of the metrics shared by all configs and the methods of any config."""
    first_config = next(iter(configs.values()))
    metric_names = [metric_name for metric_name in first_config['METRICS'] if all(metric_name in config['METRICS'] for config in configs.values())]
    for dataset_dir, config in configs.items():
        if dropped_metric_names := [metric_name for metric_name in config['METRICS'] if metric_name not in metric_names]:
            Logger.log_info(f'metrics {", ".join(dropped_metric_names)} of dataset {dataset_dir.name} are not shared by all datasets -> not aggregated')
    unranked_method_names = list(dict.fromkeys(method_name for config in configs.values() for method_name in config.get('UNRANKED', [])))
    method_names = list(dict.fromkeys(method_name for config in configs.values() for method_name in config['METHODS'] if method_name not in unranked_method_names))
    metrics = [known_metrics[metric_name] for metric_name in metric_names]
    rows = {
        method_name: [
            metric.format(averages[dataset_dir].get(method_name, {}).get(metric_name))
            for dataset_dir in configs
            for metric_name, metric in zip(metric_names, metrics)
        ]
        for method_name in dict.fromkeys(unranked_method_names + method_names)
    }
    higher_is_better = [metric.higher_is_better for metric in metrics]
    with open(root_dir / 'latex_tables_aggregated.txt', 'w') as f:
        f.write(build_latex_aggregated_table(
            table=rank_and_color(get_latex_rows(rows, method_names), higher_is_better * len(configs)),
            unranked=get_latex_rows(rows, unranked_method_names),
            metric_names=metric_names,
            higher_is_better=higher_is_better,
            dataset_names=[dataset_dir.name for dataset_dir in configs],
        ) + '\n')
    Logger.log_info(f'aggregated table written to {root_dir}')


def main(*, root_dir: Path, multiple_datasets: bool, config_only: bool) -> None:
    dataset_dirs = [root_dir / name for name in list_sorted_directories(root_dir) if list_scenes(root_dir / name)] if multiple_datasets else [root_dir]
    configs = {dataset_dir: load_config(dataset_dir) for dataset_dir in dataset_dirs}
    if config_only:
        return
    torch.hub.set_dir(str(Framework.Directories.CACHE_DIR))  # usually set by Framework.setup(), which needs a training config
    averages = {dataset_dir: process_dataset(dataset_dir, config) for dataset_dir, config in configs.items()}
    if multiple_datasets:
        write_aggregated_table(root_dir, configs, averages)


if __name__ == '__main__':
    warnings.filterwarnings('ignore')
    parser = ArgumentParser(
        prog='generate_tables.py',
        description='Computes and tabulates image quality metrics for multiple methods on the scenes of a dataset.'
    )
    parser.add_argument(
        '-d', '--dir', action='store', dest='root_dir', default=None,
        metavar='path/to/results/directory', required=True,
        help='A directory containing test set renderings of various methods for each scene of a dataset.'
    )
    parser.add_argument(
        '-m', '--multiple_datasets', action='store_true', dest='multiple_datasets',
        help='If set, processes every subdirectory of the given directory as a dataset and writes an additional aggregated table.'
    )
    parser.add_argument(
        '-c', '--config_only', action='store_true', dest='config_only',
        help='If set, only writes default config files (if they do not exist yet) without computing any metrics.'
    )
    args, _ = parser.parse_known_args()
    Logger.set_mode(Logger.MODE_VERBOSE)
    main(root_dir=Path(args.root_dir), multiple_datasets=args.multiple_datasets, config_only=args.config_only)
