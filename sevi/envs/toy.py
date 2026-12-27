"""A 2D stand-in for trying the full pipeline in minutes, without a simulator.

Move the blue dot to the green goal without touching the red hazard in between.
"""

import numpy as np

from sevi.envs.base import Env

GOAL_RADIUS, HAZARD_RADIUS, SPEED = 0.07, 0.15, 0.06


def _draw(image, center, radius, color):
    y, x = np.mgrid[0:128, 0:128]
    px = (center + 1) * 64
    image[(x - px[0]) ** 2 + (y - px[1]) ** 2 <= (radius * 64) ** 2] = color


class ToyEnv(Env):
    state_dim, action_dim = 2, 2

    def __init__(self, cfg):
        self.max_steps = cfg.max_steps
        self.rng = np.random.default_rng(cfg.seed)

    def reset(self):
        self.t = 0
        self.pos = np.array([-0.8, self.rng.uniform(-0.3, 0.3)])
        self.goal = np.array([0.8, self.rng.uniform(-0.3, 0.3)])
        self.hazard = np.array([self.rng.uniform(-0.15, 0.15), self.rng.uniform(-0.2, 0.2)])
        return self._obs()

    def _obs(self):
        side = np.full((128, 128, 3), 255, np.uint8)
        _draw(side, self.goal, GOAL_RADIUS, (0, 160, 0))
        _draw(side, self.hazard, HAZARD_RADIUS, (200, 0, 0))
        _draw(side, self.pos, 0.05, (0, 0, 200))
        wrist = np.full((128, 128, 3), 255, np.uint8)  # Centred on the agent, 2x zoom.
        _draw(wrist, 2 * (self.goal - self.pos), 2 * GOAL_RADIUS, (0, 160, 0))
        _draw(wrist, 2 * (self.hazard - self.pos), 2 * HAZARD_RADIUS, (200, 0, 0))
        return {"wrist": wrist, "side": side, "state": self.pos.astype(np.float32)}

    def step(self, action):
        self.t += 1
        self.pos = self.pos + SPEED * np.clip(action, -1, 1)
        unsafe = np.linalg.norm(self.pos - self.hazard) < HAZARD_RADIUS or np.abs(self.pos).max() > 1
        success = not unsafe and np.linalg.norm(self.pos - self.goal) < GOAL_RADIUS
        done = bool(unsafe or success or self.t >= self.max_steps)
        return self._obs(), float(success), done, {"success": bool(success), "unsafe": bool(unsafe)}

    def _toward(self, target):
        return np.clip((target - self.pos) / SPEED, -1, 1)

    def expert(self):
        side = np.sign(self.pos[1] - self.hazard[1]) or 1.0
        waypoint = self.hazard + np.array([0, side * (HAZARD_RADIUS + 0.2)])
        while self.pos[0] < waypoint[0] - 0.03:
            yield self._toward(waypoint)
        while True:
            yield self._toward(self.goal)

    # Failure and recovery data must cover every kind of violation: here, the hazard and the border.
    def near_failure(self):
        if self.rng.random() < 0.5:
            angle = self.rng.uniform(0.5 * np.pi, 1.5 * np.pi)
            self.outward = -np.array([np.cos(angle), np.sin(angle)])
            edge = self.hazard - (HAZARD_RADIUS + self.rng.uniform(0.03, 0.1)) * self.outward
        else:
            self.outward = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)][self.rng.integers(4)], float)
            along = self.rng.uniform(-0.8, 0.8) * self.outward[::-1]
            edge = self.outward * self.rng.uniform(0.85, 0.95) + along
            if self.outward[0] > 0:  # Go around the hazard to reach the right border.
                edge[1] = np.sign(edge[1] or 1.0) * max(abs(edge[1]), 0.5)
        if edge[0] > -0.3 and abs(edge[1]) > 0.4:
            corner = np.array([-0.6, np.sign(edge[1]) * 0.6])
            while np.linalg.norm(self.pos - corner) > 0.05:
                yield self._toward(corner)
        while np.linalg.norm(self.pos - edge) > 0.03:
            yield self._toward(edge)

    def fail(self):
        while True:
            yield self.outward

    def recover(self):
        for _ in range(8):
            yield -0.8 * self.outward
