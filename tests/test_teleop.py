import numpy as np
import pytest

from sevi.envs.base import Env

tk = pytest.importorskip("tkinter")


class Line(Env):
    """One axis: unsafe below -1, solved above +1."""

    cameras, state_dim, action_dim, max_steps = ("front",), 1, 4, 100

    def _obs(self):
        return {"front": np.zeros((128, 128, 3), np.uint8), "state": np.array([self.x], np.float32)}

    def reset(self):
        self.x, self.t = 0.0, 0
        return self._obs()

    def step(self, action):
        self.x, self.t = self.x + action[0], self.t + 1
        success, unsafe = self.x > 1, self.x < -1
        return self._obs(), 0.0, bool(success or unsafe or self.t >= 100), {"success": bool(success), "unsafe": bool(unsafe), "violations": []}


@pytest.fixture
def teleop():
    from sevi.teleop import Teleop

    try:
        t = Teleop("keyboard", 4, hz=1000)
    except tk.TclError:
        pytest.skip("no display")
    t.root.unbind("<FocusOut>")  # Real window events must not release the simulated keys.
    t.root.withdraw()
    yield t
    t.root.destroy()


def play(teleop, *script):
    """Feeds one entry of `script` before every read: a set of held keys, or the name of a pressed key."""
    script, read = list(script), teleop.read

    def scripted():
        if script:
            entry = script.pop(0)
            teleop.held.clear()
            if isinstance(entry, str):
                teleop.press(entry)
            else:
                teleop.held |= entry
        return read()

    teleop.read = scripted


def test_success_and_failure(teleop):
    play(teleop, {"w", "shift_l"}, {"w"})
    episode, outcome, _ = teleop.episode(Line(), "success")
    assert outcome == "success" and np.allclose(episode["action"][:2, 0], [1.0, 0.3])
    assert (episode["action"][:, 3] == -1).all()  # gripper open
    teleop.read = type(teleop).read.__get__(teleop)
    play(teleop, {"s"})
    episode, outcome, _ = teleop.episode(Line(), "failure")
    assert outcome == "unsafe" and episode["unsafe"][-1] == 1


def test_recovery_is_recorded_between_two_enters(teleop):
    play(teleop, {"s"}, {"s"}, "Return", {"w"}, {"w"}, "Return")
    episode, outcome, _ = teleop.episode(Line(), "recovery")
    assert outcome == "timeout" and len(episode["action"]) == 2 and (episode["action"][:, 0] > 0).all()
    assert np.isclose(episode["obs"]["state"][0, 0], -0.6)


def test_gripper_and_discard(teleop):
    play(teleop, "space", {"w"}, "BackSpace")
    assert teleop.episode(Line(), "success")[0] is None
    assert teleop.gripper == 1.0
