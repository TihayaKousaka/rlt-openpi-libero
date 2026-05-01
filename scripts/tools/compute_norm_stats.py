"""Compute normalization statistics for a config and dataset.

Computes mean and standard deviation of states and actions and writes them
to an OpenPI assets directory.

Adapted from openpi/scripts/compute_norm_stats.py to run inside rlt-openpi.

Examples:
    uv run python scripts/tools/compute_norm_stats.py --config-name pi05_droid_finetune
    uv run python scripts/tools/compute_norm_stats.py --config-name pi05_droid_finetune --max-frames 5000
    uv run python scripts/tools/compute_norm_stats.py --config-name pi0_libero \
        --repo-path /path/to/libero10_task0_sft \
        --output-root /path/to/checkpoint_dir/assets
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import tqdm
import tyro

import openpi.models.model as _model
import openpi.shared.normalize as normalize
import openpi.training.config as _config
import openpi.training.data_loader as _data_loader
import openpi.transforms as transforms


class RemoveStrings(transforms.DataTransformFn):
    def __call__(self, x: dict) -> dict:
        return {k: v for k, v in x.items() if not np.issubdtype(np.asarray(v).dtype, np.str_)}


@dataclasses.dataclass
class Config:
    config_name: str
    """OpenPI config name, e.g. pi05_droid_finetune or pi0_libero."""

    max_frames: int | None = None
    """Optional cap on the number of frames used to estimate stats."""

    repo_id: str = ""
    """Optional LeRobot repo ID override."""

    repo_path: str = ""
    """Optional path to a local LeRobot dataset directory.

    When set, this overrides ``repo_id`` by exporting
    ``HF_LEROBOT_HOME=<repo_path.parent>`` and using
    ``<repo_path.name>`` as the effective repo ID.
    """

    output_root: str = ""
    """Optional root directory to write stats under.

    Stats are saved to ``<output_root>/<asset_id>``. This is useful for
    checkpoints that do not bundle OpenPI assets, e.g.
    ``<checkpoint_dir>/assets/physical-intelligence/libero``.
    """


def create_torch_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    model_config: _model.BaseModelConfig,
    num_workers: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    if data_config.repo_id is None:
        raise ValueError("Data config must have a repo_id")
    dataset = _data_loader.create_torch_dataset(data_config, action_horizon, model_config)
    dataset = _data_loader.TransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
        shuffle = True
    else:
        num_batches = len(dataset) // batch_size
        shuffle = False
    data_loader = _data_loader.TorchDataLoader(
        dataset,
        local_batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def create_rlds_dataloader(
    data_config: _config.DataConfig,
    action_horizon: int,
    batch_size: int,
    max_frames: int | None = None,
) -> tuple[_data_loader.Dataset, int]:
    dataset = _data_loader.create_rlds_dataset(data_config, action_horizon, batch_size, shuffle=False)
    dataset = _data_loader.IterableTransformedDataset(
        dataset,
        [
            *data_config.repack_transforms.inputs,
            *data_config.data_transforms.inputs,
            RemoveStrings(),
        ],
        is_batched=True,
    )
    if max_frames is not None and max_frames < len(dataset):
        num_batches = max_frames // batch_size
    else:
        num_batches = len(dataset) // batch_size
    data_loader = _data_loader.RLDSDataLoader(
        dataset,
        num_batches=num_batches,
    )
    return data_loader, num_batches


def _resolve_repo_id_and_home(repo_id: str, repo_path: str) -> str:
    if not repo_path:
        return repo_id

    dataset_path = Path(repo_path).expanduser().resolve()
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"{dataset_path} is not a LeRobot dataset directory "
            f"(missing {info_path.relative_to(dataset_path)})"
        )

    os.environ["HF_LEROBOT_HOME"] = str(dataset_path.parent)
    return dataset_path.name


def main(cli_config: Config) -> None:
    config = _config.get_config(cli_config.config_name)
    data_config = config.data.create(config.assets_dirs, config.model)

    effective_repo_id = _resolve_repo_id_and_home(cli_config.repo_id, cli_config.repo_path)
    if effective_repo_id:
        data_config = dataclasses.replace(data_config, repo_id=effective_repo_id)

    if data_config.rlds_data_dir is not None:
        data_loader, num_batches = create_rlds_dataloader(
            data_config, config.model.action_horizon, config.batch_size, cli_config.max_frames
        )
    else:
        data_loader, num_batches = create_torch_dataloader(
            data_config,
            config.model.action_horizon,
            config.batch_size,
            config.model,
            config.num_workers,
            cli_config.max_frames,
        )

    keys = ["state", "actions"]
    stats = {key: normalize.RunningStats() for key in keys}

    for batch in tqdm.tqdm(data_loader, total=num_batches, desc="Computing stats"):
        for key in keys:
            stats[key].update(np.asarray(batch[key]))

    norm_stats = {key: stats.get_statistics() for key, stats in stats.items()}

    asset_id = data_config.asset_id or data_config.repo_id
    if asset_id is None:
        raise ValueError("Cannot determine asset_id or repo_id for writing norm stats.")

    if cli_config.output_root:
        output_path = Path(cli_config.output_root).expanduser().resolve() / asset_id
    else:
        output_path = config.assets_dirs / asset_id
    print(f"Writing stats to: {output_path}")
    normalize.save(output_path, norm_stats)


if __name__ == "__main__":
    main(tyro.cli(Config))
