"""Record episodes by hand, with the keyboard or a SpaceMouse. Works with any Env.

A window shows the robot's cameras. Time stands still while there is no input, so there is no rush
and no idle steps end up in the data.
"""

import time
import tkinter as tk

import numpy as np

from sevi.data import EpisodeRecorder

HELP = """Move        W/S away from/towards the robot    A/D its left/right    R/F up/down
Turn        I/K pitch    J/L roll    U/O yaw    (7-D actions only)
Gripper     Space        Fast  hold Shift        Let time pass  hold T
Backspace   discard this episode"""
HELP_RECOVERY = "\nEnter       start recording once close to failure, Enter again when the robot is safe"

# key: (axis, direction) in the robot base frame, x forward, y left, z up
KEYS = {
    "w": (0, 1), "s": (0, -1), "a": (1, 1), "d": (1, -1), "r": (2, 1), "f": (2, -1),
    "l": (3, 1), "j": (3, -1), "i": (4, 1), "k": (4, -1), "u": (5, 1), "o": (5, -1),
}  # fmt: skip
GRIPPER_STEPS = 10  # Steps that run by themselves after the gripper key, so that it can close.


class Teleop:
    def __init__(self, device, action_dim, hz=20, slow=0.3):
        self.action_dim, self.period, self.slow = action_dim, 1 / hz, slow
        self.held, self.releases, self.events = set(), {}, set()
        self.root = tk.Tk()
        self.root.title("SEVI teleoperation")
        self.picture, self.text = tk.Label(self.root), tk.Label(self.root, font="TkFixedFont", justify="left")
        self.picture.pack(), self.text.pack(anchor="w", padx=8, pady=8)
        self.root.bind("<KeyPress>", lambda e: self.press(e.keysym))
        self.root.bind("<KeyRelease>", lambda e: self.release(e.keysym))
        self.root.bind("<FocusOut>", lambda e: self.held.clear())
        self.root.protocol("WM_DELETE_WINDOW", lambda: self.events.add("quit"))
        self.mouse = None
        if device == "spacemouse":
            import pyspacemouse  # pip install pyspacemouse

            if not pyspacemouse.open():
                raise RuntimeError("No SpaceMouse found.")
            self.mouse, self.mouse_button = pyspacemouse, False
        self.new_episode()

    def new_episode(self):
        self.gripper, self.free_steps = -1.0, 0
        self.held.clear(), self.events.clear()

    def press(self, key):
        key = key.lower()
        if key in self.releases:  # Holding a key makes X11 send release + press pairs. Ignore them.
            self.root.after_cancel(self.releases.pop(key))
        elif key not in self.held:
            if key == "space":
                self.toggle_gripper()
            elif key in ("return", "backspace"):
                self.events.add(key)
        self.held.add(key)

    def release(self, key):
        key = key.lower()

        def forget():
            self.releases.pop(key, None)
            self.held.discard(key)

        if key not in self.releases:
            self.releases[key] = self.root.after(30, forget)

    def toggle_gripper(self):
        self.gripper, self.free_steps = -self.gripper, GRIPPER_STEPS

    def show(self, obs, cameras, status):
        image = np.concatenate([obs[c] for c in cameras], axis=1).repeat(3, 0).repeat(3, 1)
        ppm = b"P6 %d %d 255 " % (image.shape[1], image.shape[0]) + image.tobytes()
        self.photo = tk.PhotoImage(data=ppm)  # Tk does not keep a reference itself.
        self.picture.config(image=self.photo)
        self.text.config(text=status)

    def read(self):
        """Waits for input. Returns the action, or None if there is an event to handle."""
        while True:
            start = time.time()
            self.root.update()
            if self.events:
                return None
            motion = np.zeros(6)
            speed = 1.0 if self.held & {"shift_l", "shift_r"} else self.slow
            for key in self.held & KEYS.keys():
                axis, sign = KEYS[key]
                motion[axis] += sign * speed
            if self.mouse:
                s = self.mouse.read()
                motion += [s.y, -s.x, s.z, s.roll, s.pitch, -s.yaw]
                if any(s.buttons) and not self.mouse_button:
                    self.toggle_gripper()
                self.mouse_button = any(s.buttons)
            active = np.abs(motion[: self.action_dim - 1]).max() > 0.02
            time.sleep(max(0.0, self.period - (time.time() - start)))
            if active or self.free_steps > 0 or "t" in self.held:
                self.free_steps = max(0, self.free_steps - 1)
                return np.append(np.clip(motion[: self.action_dim - 1], -1, 1), self.gripper).astype(np.float32)

    def episode(self, env, kind):
        """Same return value as `scripted_episode` in scripts/collect.py."""
        self.new_episode()
        obs, info = env.reset(), {}
        recorder = None if kind in ("recovery", "rescue") else EpisodeRecorder(obs)
        done, steps = False, 0
        while not done:
            state = "recording" if recorder is not None else "not recording yet"
            self.show(obs, env.cameras, f"{kind}: {state}, step {steps} of {env.max_steps}\n\n{HELP}{HELP_RECOVERY if kind in ('recovery', 'rescue') else ''}")
            action = self.read()
            if action is None:
                if "quit" in self.events:
                    raise KeyboardInterrupt
                if "backspace" in self.events:
                    return None, "by hand", []
                self.events.clear()  # Enter
                if kind in ("recovery", "rescue"):
                    if recorder is not None:
                        break
                    recorder = EpisodeRecorder(obs)
                continue
            obs, reward, done, info = env.step(action)
            steps += 1
            if recorder is not None:
                recorder.add(action, obs, reward, info["success"] or info["unsafe"], info["unsafe"])
        if not recorder:  # None, or no steps
            return None, "empty", info.get("violations", [])
        return recorder.episode(), "unsafe" if info["unsafe"] else "success" if info["success"] else "timeout", info.get("violations", [])
