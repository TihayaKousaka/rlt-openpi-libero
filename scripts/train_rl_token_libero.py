"""Local-only Stage 1 training entrypoint for LIBERO.

This bypasses Hugging Face / LeRobot repo resolution entirely and reads a
local LIBERO dataset directory directly from disk.
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path

import tyro

from rlt_openpi.data.libero_local import (
    build_local_libero_iterator,
    compute_norm_stats_local,
    load_libero_episodes,
    load_libero_info,
    save_norm_stats_local,
)
from rlt_openpi.training.config import RLTokenTrainConfig
from rlt_openpi.training.rl_token_trainer import RLTokenTrainer
from rlt_openpi.utils.logging import Logger
from rlt_openpi.vla.config import load_vla_config
from rlt_openpi.vla.vla_wrapper import VLAWrapper

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
log = logging.getLogger(__name__)


@dataclasses.dataclass
class TrainConfig:
    train: RLTokenTrainConfig = dataclasses.field(
        default_factory=lambda: RLTokenTrainConfig(vla_config_name="pi0_libero")
    )
    """Stage 1 optimization and checkpoint settings."""

    dataset_path: str = "RECAP-Libero10-Task0-48succ-Data/libero10_task0_sft"
    """Path to a local LIBERO LeRobot-style dataset directory."""

    success_only: bool = False
    """Keep only successful episodes from the local dataset."""

    auto_compute_norm_stats: bool = True
    """Write missing norm stats into the checkpoint assets directory before loading VLA."""

    overwrite_norm_stats: bool = False
    """Recompute norm stats even if the target asset directory already exists."""

    window_stride: int = 1
    """Stride for sampling action windows inside each episode."""

    shuffle: bool = True
    """Shuffle episodes and window starts when building the infinite iterator."""

    seed: int = 0
    """Random seed for episode/window shuffling."""


def _norm_stats_output_path(checkpoint_path: str, asset_id: str) -> Path:
    checkpoint_dir = Path(checkpoint_path).expanduser().resolve().parent
    return checkpoint_dir / "assets" / asset_id


def _ensure_norm_stats(config: TrainConfig, episodes) -> None:
    train_config = load_vla_config(config.train.vla_config_name)
    data_config = train_config.data.create(train_config.assets_dirs, train_config.model)
    asset_id = data_config.asset_id
    if asset_id is None:
        raise ValueError(f"{config.train.vla_config_name} has no asset_id; cannot write norm stats.")

    output_path = _norm_stats_output_path(config.train.vla_checkpoint_dir, asset_id)
    if output_path.exists() and not config.overwrite_norm_stats:
        log.info("Norm stats already present at %s", output_path)
        return
    if not config.auto_compute_norm_stats and not output_path.exists():
        raise FileNotFoundError(
            f"Missing norm stats at {output_path}. Enable auto_compute_norm_stats or create them manually."
        )

    norm_stats = compute_norm_stats_local(config.dataset_path, episodes)
    save_norm_stats_local(output_path, norm_stats)


def main(config: TrainConfig) -> None:
    log.info("LIBERO Stage 1 config: %s", config)
    dataset_info = load_libero_info(config.dataset_path)
    log.info(
        "Dataset: %s | episodes=%s | fps=%s",
        config.dataset_path,
        dataset_info.get("total_episodes"),
        dataset_info.get("fps"),
    )

    episodes = load_libero_episodes(
        config.dataset_path,
        success_only=config.success_only,
    )
    _ensure_norm_stats(config, episodes)

    log.info(
        "Loading VLA: config=%s, checkpoint=%s",
        config.train.vla_config_name,
        config.train.vla_checkpoint_dir,
    )
    vla = VLAWrapper(
        checkpoint_path=config.train.vla_checkpoint_dir,
        config_name=config.train.vla_config_name,
        device="cuda",
    )

    trainer = RLTokenTrainer(config.train, device="cuda")
    rl_logger = Logger.from_train_config(config.train)

    data_iter = build_local_libero_iterator(
        dataset_path=config.dataset_path,
        episodes=episodes,
        batch_size=config.train.batch_size,
        action_horizon=vla.action_horizon,
        vla=vla,
        window_stride=config.window_stride,
        seed=config.seed,
        shuffle=config.shuffle,
    )

    trainer.train(vla, data_iter, log_fn=rl_logger.log)
    rl_logger.finish()


if __name__ == "__main__":
    main(tyro.cli(TrainConfig))
