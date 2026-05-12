"""Greedy evaluation and live visualization over N episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..core.dqn_agent import DQNAgent
from ..core.lunar_lander import make_env
from ..utils.paths import project_path, project_relpath


def _run_greedy_episode(
    agent: DQNAgent,
    env: Any,
    *,
    reset_seed: int,
    max_t: int | None = None,
    render: bool = False,
) -> float:
    """Run one greedy episode, optionally rendering each step."""
    state, _ = env.reset(seed=reset_seed)
    if render:
        env.render()

    total_reward = 0.0
    step_idx = 0
    done = False
    while not done:
        action = agent.act(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += float(reward)
        done = bool(terminated or truncated)
        step_idx += 1
        if max_t is not None and step_idx >= max_t:
            break
    return total_reward


def _normalize_frame(frame: np.ndarray) -> np.ndarray:
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim != 3:
        raise ValueError(f"Expected RGB frame with 3 dims, got shape={arr.shape!r}")
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def _annotate_frame(frame: np.ndarray, text: str) -> np.ndarray:
    frame_bgr = cv2.cvtColor(_normalize_frame(frame), cv2.COLOR_RGB2BGR)
    cv2.rectangle(frame_bgr, (8, 8), (min(frame_bgr.shape[1] - 8, 500), 42), (0, 0, 0), thickness=-1)
    cv2.putText(
        frame_bgr,
        text,
        (16, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame_bgr


def _capture_rgb_frame(env: Any) -> np.ndarray:
    frame = env.render()
    if frame is None:
        raise RuntimeError("Expected rgb_array render output, but env.render() returned None")
    return _normalize_frame(frame)


def load_agent_for_eval(cfg: dict[str, Any], checkpoint: Path | str) -> DQNAgent:
    """Build agent with same architecture/hyperparams as training, then load weights."""
    env_id = str(cfg["env_id"])
    env = make_env(env_id)
    state_size = int(env.observation_space.shape[0])
    action_size = int(env.action_space.n)
    env.close()

    from .train import build_agent_hyperparams

    hp = build_agent_hyperparams(cfg)
    agent = DQNAgent(state_size, action_size, hp)
    agent.load(str(checkpoint))
    return agent


def run_evaluation(agent: DQNAgent, cfg: dict[str, Any], *, quiet: bool = False) -> list[float]:
    """Run ``evaluation.n_episodes`` greedy episodes; epsilon forced to 0."""
    env_id = str(cfg["env_id"])
    env = make_env(env_id)
    n_episodes = int(cfg["evaluation"]["n_episodes"])
    test_seed = int(cfg["evaluation"]["test_seed"])
    max_t = int(cfg.get("training", {}).get("max_t", 1000))

    scores: list[float] = []
    old_eps = float(agent.epsilon)
    agent.epsilon = 0.0
    try:
        for ep in range(1, n_episodes + 1):
            total_reward = _run_greedy_episode(agent, env, reset_seed=test_seed + ep, max_t=max_t)
            scores.append(total_reward)
            if not quiet:
                print(f"\r测试 Episode {ep:3d}/{n_episodes} | Score: {total_reward:8.2f}", end="")
    finally:
        agent.epsilon = old_eps
        env.close()

    mean = float(np.mean(scores))
    std = float(np.std(scores))
    if not quiet:
        print(f"\n测试完成 | 平均分: {mean:.2f} ± {std:.2f}")
    return scores


def run_visualization(
    agent: DQNAgent,
    cfg: dict[str, Any],
    *,
    n_episodes: int | None = None,
    render_mode: str | None = None,
    video_path: Path | str | None = None,
    quiet: bool = False,
) -> tuple[list[float], Path | None]:
    """Run a short greedy rollout with live rendering for qualitative inspection."""
    vis_cfg = dict(cfg.get("visualization", {}) or {})
    env_id = str(cfg["env_id"])
    n_episodes = int(n_episodes if n_episodes is not None else vis_cfg.get("n_episodes", 10))
    render_mode = str(render_mode if render_mode is not None else vis_cfg.get("render_mode", "human"))
    vis_seed = int(vis_cfg.get("seed", cfg["evaluation"]["test_seed"]))
    max_t = int(cfg.get("training", {}).get("max_t", 1000))
    save_video = bool(vis_cfg.get("save_video", True))
    video_fps = int(vis_cfg.get("video_fps", 30))
    episode_pause_frames = int(vis_cfg.get("episode_pause_frames", 12))
    resolved_video_path = project_path(video_path) if (save_video and video_path is not None) else None

    env = make_env(env_id, render_mode=render_mode)
    capture_env = None
    if save_video:
        capture_env = env if render_mode == "rgb_array" else make_env(env_id, render_mode="rgb_array")

    scores: list[float] = []
    old_eps = float(agent.epsilon)
    agent.epsilon = 0.0
    writer: cv2.VideoWriter | None = None
    last_frame_bgr: np.ndarray | None = None

    if not quiet:
        print(f"可视化开始 | env={env_id} | render_mode={render_mode} | episodes={n_episodes}")
        if resolved_video_path is not None:
            print(f"视频将保存至: {project_relpath(resolved_video_path)}")

    try:
        for ep in range(1, n_episodes + 1):
            reset_seed = vis_seed + ep
            state, _ = env.reset(seed=reset_seed)
            if render_mode == "human":
                env.render()

            if capture_env is not None:
                if capture_env is env:
                    frame_rgb = _capture_rgb_frame(capture_env)
                else:
                    capture_env.reset(seed=reset_seed)
                    frame_rgb = _capture_rgb_frame(capture_env)
                overlay = f"Episode {ep}/{n_episodes} | Score 0.00"
                last_frame_bgr = _annotate_frame(frame_rgb, overlay)
                if writer is None and resolved_video_path is not None:
                    resolved_video_path.parent.mkdir(parents=True, exist_ok=True)
                    height, width = last_frame_bgr.shape[:2]
                    writer = cv2.VideoWriter(
                        str(resolved_video_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        float(video_fps),
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Failed to open video writer for {resolved_video_path}")
                if writer is not None:
                    writer.write(last_frame_bgr)

            total_reward = 0.0
            done = False
            step_idx = 0
            while not done:
                action = agent.act(state)
                state, reward, terminated, truncated, _ = env.step(action)
                total_reward += float(reward)
                done = bool(terminated or truncated)
                step_idx += 1
                if capture_env is not None:
                    if capture_env is not env:
                        capture_env.step(action)
                    frame_rgb = _capture_rgb_frame(capture_env)
                    overlay = f"Episode {ep}/{n_episodes} | Step {step_idx:04d} | Score {total_reward:7.2f}"
                    last_frame_bgr = _annotate_frame(frame_rgb, overlay)
                    if writer is not None:
                        writer.write(last_frame_bgr)
                if step_idx >= max_t:
                    break

            scores.append(total_reward)
            if not quiet:
                print(f"可视化 Episode {ep:2d}/{n_episodes} | Score: {total_reward:8.2f}")
            if writer is not None and last_frame_bgr is not None and episode_pause_frames > 0:
                for _ in range(episode_pause_frames):
                    writer.write(last_frame_bgr)
    finally:
        agent.epsilon = old_eps
        if writer is not None:
            writer.release()
        if capture_env is not None and capture_env is not env:
            capture_env.close()
        env.close()

    mean = float(np.mean(scores))
    std = float(np.std(scores))
    if not quiet:
        print(f"可视化完成 | 平均分: {mean:.2f} ± {std:.2f}")
        if resolved_video_path is not None:
            print(f"视频已保存至: {project_relpath(resolved_video_path)}")
    return scores, resolved_video_path
