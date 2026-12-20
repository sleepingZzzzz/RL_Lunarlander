"""Synchronized review of recorded greedy episodes. No policy calls during playback."""

from __future__ import annotations

from contextlib import ExitStack, closing
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from ..core.lunar_lander import make_env
from .rollout import Episode


def _panel(image: np.ndarray, ep: Episode, frame: int, score: float, label: str) -> np.ndarray:
    x, _, vx, vy, angle = ep.states[frame, :5]
    status = ep.reason if frame == len(ep.actions) else "running"
    header = np.full((72, image.shape[1], 3), (16, 26, 42), dtype=np.uint8)
    lines = [
        f"{label}    seed {ep.seed}    step {frame}/{len(ep.actions)}",
        f"Return {score:7.2f}    {status}",
        f"x {x:+.2f}    vx {vx:+.2f}    vy {vy:+.2f}    angle {angle:+.2f}",
    ]
    for i, line in enumerate(lines):
        color = (112, 226, 206) if i == 1 else (225, 235, 250)
        cv2.putText(header, line, (12, 19 + 22*i), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA)
    return np.vstack((header, image))


def frames(env_id: str, pair: list[Episode]) -> Iterator[np.ndarray]:
    """Hold each finished side on its last frame until both episodes have ended."""
    if len(pair) not in (1, 2) or len({e.seed for e in pair}) != 1:
        raise ValueError("Playback needs one or two episodes with the same reset seed")
    labels = ["Policy"] if len(pair) == 1 else ["Baseline", "Comparison"]
    with ExitStack() as stack:
        envs = [stack.enter_context(closing(make_env(env_id, render_mode="rgb_array"))) for _ in pair]
        panels = []
        scores = [0.0] * len(pair)
        for i, (env, ep) in enumerate(zip(envs, pair, strict=True)):
            state, _ = env.reset(seed=ep.seed)
            if not np.allclose(state, ep.states[0], atol=1e-6):
                raise ValueError(f"Initial state differs for seed {ep.seed}. Check the environment version.")
            panels.append(_panel(env.render(), ep, 0, 0, labels[i]))
        yield np.hstack(panels)
        for t in range(max(len(ep.actions) for ep in pair)):
            for i, (env, ep) in enumerate(zip(envs, pair, strict=True)):
                if t >= len(ep.actions):
                    continue
                state, reward, terminated, truncated, _ = env.step(int(ep.actions[t]))
                if (not np.allclose(state, ep.states[t+1], atol=1e-6)
                        or not np.isclose(reward, ep.rewards[t], atol=1e-6)
                        or ((terminated or truncated) and t + 1 < len(ep.actions))):
                    raise ValueError(f"Playback diverged at seed {ep.seed}, step {t + 1}")
                scores[i] += reward
                panels[i] = _panel(env.render(), ep, t+1, scores[i], labels[i])
            yield np.hstack(panels)


def export_video(env_id: str, scenes: list[list[Episode]], path: Path, fps: int, pause: int) -> None:
    writer = None
    try:
        for pair in scenes:
            for frame in frames(env_id, pair):
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                    if not writer.isOpened():
                        raise RuntimeError(f"Could not open video writer for {path}")
                writer.write(bgr)
            for _ in range(pause):
                writer.write(bgr)
    finally:
        if writer is not None:
            writer.release()


def review(env_id: str, scenes: list[list[Episode]], fps: int = 30) -> None:
    """Manual scene navigation. Restarting consumes the original actions, never a fresh rollout."""
    import pygame

    if not scenes or fps < 1:
        raise ValueError("At least one episode and a positive playback rate are required")
    pygame.display.init()
    pygame.font.init()
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 21)
    screen = None
    index = 0
    loop = False
    rates = (0.5, 1.0, 2.0)
    rate = 1
    try:
        while True:
            paused = False
            ended = False
            restart = False
            with closing(frames(env_id, scenes[index])) as stream:
                first = next(stream)
                height, width = first.shape[:2]
                if screen is None:
                    screen = pygame.display.set_mode((width, height + 55))
                    pygame.display.set_caption("LunarLander | Recorded evaluation")
                surface = pygame.surfarray.make_surface(first.swapaxes(0, 1))
                while not restart:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            return
                        if event.type != pygame.KEYDOWN:
                            continue
                        if event.key == pygame.K_ESCAPE:
                            return
                        if event.key == pygame.K_SPACE:
                            paused = not paused
                        if event.key == pygame.K_l:
                            loop = not loop
                            restart = ended and loop
                        if event.key in (pygame.K_UP, pygame.K_DOWN):
                            rate = min(2, max(0, rate + (1 if event.key == pygame.K_UP else -1)))
                        if event.key == pygame.K_r:
                            restart = True
                        if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                            delta = 1 if event.key == pygame.K_RIGHT else -1
                            if 0 <= index + delta < len(scenes):
                                index += delta
                                restart = True
                        if restart:
                            break
                    if restart:
                        break
                    screen.fill((16, 26, 42))
                    screen.blit(surface, (0, 0))
                    mode = "Finished" if ended else ("Paused" if paused else "Playing")
                    caption = f"Scene {index + 1}/{len(scenes)}    {mode}    {rates[rate]:g}x    Loop {'on' if loop else 'off'}"
                    keys = "R replay   L loop   Space pause   Up/Down speed   Esc quit"
                    caption += "    Left / Right: change scene"
                    for line, y in [(caption, height+7), (keys, height+30)]:
                        screen.blit(font.render(line, True, (226, 236, 249)), (12, y))
                    pygame.display.flip()
                    clock.tick(round(fps * rates[rate]) if not paused and not ended else 25)
                    if not paused and not ended:
                        frame = next(stream, None)
                        if frame is None:
                            ended = True
                            restart = loop
                        else:
                            surface = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
    finally:
        pygame.display.quit()
        pygame.font.quit()
