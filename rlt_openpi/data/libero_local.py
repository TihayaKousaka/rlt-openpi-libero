"""Local-only LIBERO Stage 1 data utilities.

This module intentionally bypasses Hugging Face dataset resolution. It reads
the RECAP / LeRobot-on-disk layout directly from a local directory containing:

    meta/info.json
    meta/episodes.jsonl
    data/chunk-*/episode_*.parquet
    videos/chunk-*/image/episode_*.mp4
    videos/chunk-*/wrist_image/episode_*.mp4
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
import random
from typing import Any, Iterator

import numpy as np
import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiberoEpisode:
    """Metadata for one local LIBERO episode."""

    episode_index: int
    length: int
    is_success: bool
    tasks: tuple[str, ...]


def require_local_libero_deps():
    """Import runtime-only dependencies with a clearer error."""
    try:
        import av  # type: ignore
        import pandas as pd  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Local LIBERO Stage 1 requires `av` and `pandas` in the training environment."
        ) from exc
    return av, pd


def load_libero_episodes(dataset_path: str | Path, *, success_only: bool = False) -> list[LiberoEpisode]:
    """Load episode metadata from a local LIBERO dataset directory."""
    dataset_path = Path(dataset_path).expanduser().resolve()
    episodes_path = dataset_path / "meta" / "episodes.jsonl"
    if not episodes_path.is_file():
        raise FileNotFoundError(f"Missing episode metadata: {episodes_path}")

    episodes: list[LiberoEpisode] = []
    with episodes_path.open() as f:
        for line in f:
            row = json.loads(line)
            ep = LiberoEpisode(
                episode_index=int(row["episode_index"]),
                length=int(row["length"]),
                is_success=bool(row.get("is_success", False)),
                tasks=tuple(row.get("tasks", [])),
            )
            if success_only and not ep.is_success:
                continue
            episodes.append(ep)

    if not episodes:
        raise ValueError(f"No episodes selected from {dataset_path} (success_only={success_only})")
    logger.info("Loaded %d LIBERO episodes from %s", len(episodes), dataset_path)
    return episodes


def load_libero_info(dataset_path: str | Path) -> dict[str, Any]:
    dataset_path = Path(dataset_path).expanduser().resolve()
    info_path = dataset_path / "meta" / "info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"Missing dataset info: {info_path}")
    return json.loads(info_path.read_text())


def compute_norm_stats_local(
    dataset_path: str | Path,
    episodes: list[LiberoEpisode],
) -> dict[str, Any]:
    """Compute OpenPI-compatible norm stats from local parquet files only."""
    _, pd = require_local_libero_deps()
    import openpi.shared.normalize as normalize

    dataset_path = Path(dataset_path).expanduser().resolve()
    info = load_libero_info(dataset_path)
    chunk_size = int(info["chunks_size"])

    stats = {
        "state": normalize.RunningStats(),
        "actions": normalize.RunningStats(),
    }

    for episode in episodes:
        df = pd.read_parquet(_parquet_path(dataset_path, chunk_size, episode.episode_index))
        stats["state"].update(np.asarray(df["state"].tolist(), dtype=np.float32))
        stats["actions"].update(np.asarray(df["actions"].tolist(), dtype=np.float32))

    return {key: value.get_statistics() for key, value in stats.items()}


def save_norm_stats_local(output_path: str | Path, norm_stats: dict[str, Any]) -> None:
    import openpi.shared.normalize as normalize

    output_path = Path(output_path).expanduser().resolve()
    logger.info("Writing LIBERO norm stats to %s", output_path)
    normalize.save(output_path, norm_stats)


def build_local_libero_iterator(
    *,
    dataset_path: str | Path,
    episodes: list[LiberoEpisode],
    batch_size: int,
    action_horizon: int,
    vla,
    window_stride: int = 1,
    seed: int = 0,
    shuffle: bool = True,
) -> Iterator[tuple[Any, torch.Tensor]]:
    """Yield infinite Stage 1 batches from a local LIBERO dataset."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    if window_stride <= 0:
        raise ValueError(f"window_stride must be positive, got {window_stride}")

    dataset_path = Path(dataset_path).expanduser().resolve()
    info = load_libero_info(dataset_path)
    chunk_size = int(info["chunks_size"])
    rng = random.Random(seed)
    av, pd = require_local_libero_deps()

    def _generator() -> Iterator[tuple[Any, torch.Tensor]]:
        batch_obs: list[dict[str, Any]] = []
        batch_actions: list[np.ndarray] = []

        while True:
            cycle_episodes = list(episodes)
            if shuffle:
                rng.shuffle(cycle_episodes)

            for episode in cycle_episodes:
                df = pd.read_parquet(_parquet_path(dataset_path, chunk_size, episode.episode_index))
                image_frames = _decode_episode_video(
                    av,
                    _video_path(dataset_path, chunk_size, episode.episode_index, "image"),
                )
                wrist_frames = _decode_episode_video(
                    av,
                    _video_path(dataset_path, chunk_size, episode.episode_index, "wrist_image"),
                )

                n_rows = min(len(df), len(image_frames), len(wrist_frames))
                if n_rows < action_horizon:
                    continue

                starts = list(range(0, n_rows - action_horizon + 1, window_stride))
                if shuffle:
                    rng.shuffle(starts)

                state_col = df["state"].tolist()
                action_col = df["actions"].tolist()
                prompt_col = df["prompt"].tolist() if "prompt" in df.columns else None

                for start in starts:
                    prompt = _normalize_prompt(
                        prompt_col[start] if prompt_col is not None else None,
                        episode.tasks,
                    )
                    obs = {
                        "observation/image": image_frames[start],
                        "observation/wrist_image": wrist_frames[start],
                        "observation/state": np.asarray(state_col[start], dtype=np.float32),
                        "prompt": prompt,
                    }
                    action_seq = np.asarray(
                        action_col[start:start + action_horizon],
                        dtype=np.float32,
                    )

                    batch_obs.append(obs)
                    batch_actions.append(action_seq)

                    if len(batch_obs) == batch_size:
                        observations = vla.preprocess_obs_batch(batch_obs)
                        actions = torch.as_tensor(
                            np.stack(batch_actions, axis=0),
                            dtype=torch.float32,
                            device=vla.device,
                        )
                        yield observations, actions
                        batch_obs = []
                        batch_actions = []

    return _generator()


def _normalize_prompt(prompt_value: Any, tasks: tuple[str, ...]) -> str:
    if isinstance(prompt_value, str) and prompt_value:
        return prompt_value
    if isinstance(prompt_value, np.ndarray):
        if prompt_value.ndim == 0:
            scalar = prompt_value.item()
            if isinstance(scalar, str) and scalar:
                return scalar
        elif prompt_value.size > 0:
            item = prompt_value.reshape(-1)[0]
            if isinstance(item, str) and item:
                return item
    if isinstance(prompt_value, (list, tuple)) and prompt_value:
        item = prompt_value[0]
        if isinstance(item, str) and item:
            return item
    if tasks:
        return tasks[0]
    return ""


def _decode_episode_video(av, video_path: Path) -> list[np.ndarray]:
    container = av.open(str(video_path))
    frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(video=0)]
    container.close()
    return frames


def _parquet_path(dataset_path: Path, chunk_size: int, episode_index: int) -> Path:
    return dataset_path / "data" / f"chunk-{episode_index // chunk_size:03d}" / f"episode_{episode_index:06d}.parquet"


def _video_path(dataset_path: Path, chunk_size: int, episode_index: int, video_key: str) -> Path:
    return (
        dataset_path
        / "videos"
        / f"chunk-{episode_index // chunk_size:03d}"
        / video_key
        / f"episode_{episode_index:06d}.mp4"
    )
