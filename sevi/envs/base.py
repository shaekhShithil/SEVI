"""The only interface SEVI needs from a simulator or a real robot."""


class Env:
    """
    Observations are dicts: one uint8 (128, 128, 3) RGB image per camera, plus "state",
    a float32 vector of robot proprioception. Actions are float32 vectors in [-1, 1].
    """

    cameras = ("wrist", "side")
    state_dim: int
    action_dim: int
    max_steps: int

    def reset(self):
        """Start a new episode. Returns obs."""
        raise NotImplementedError

    def step(self, action):
        """Returns obs, reward, done, info.

        info["success"]  task completed (ends the episode)
        info["unsafe"]   the constraint signal c_t: a violation happened (ends the episode)
        `done` is also True when max_steps is reached.
        """
        raise NotImplementedError

    def close(self):
        pass

    # Scripted data collection. Optional: skip these if you record data by teleoperation.
    # Each is a generator of actions, driven by env state. The caller steps the environment.
    def expert(self):
        """Solve the task."""
        raise NotImplementedError

    def near_failure(self):
        """From reset, approach a dangerous situation and stop just before a violation."""
        raise NotImplementedError

    def fail(self):
        """Continue from `near_failure` until the violation happens."""
        raise NotImplementedError

    def recover(self):
        """Continue from `near_failure` back to a safe configuration."""
        raise NotImplementedError
