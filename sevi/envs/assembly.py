"""Assembly tasks of Isaac Lab ("Factory"): a Franka arm holds a part and fits it onto another one.

    Isaac-Factory-PegInsert-Direct-v0   Isaac-Factory-GearMesh-Direct-v0   Isaac-Factory-NutThread-Direct-v0

Scene, reset, controller, success rule and reward terms are Isaac Lab's. Added here: two cameras, force sensing (read
as in Isaac Lab's "Forge" tasks), a stiffer arm, and what counts as unsafe: pressing too hard, and a part that slips in
the gripper. Needs Isaac Lab.
"""

import argparse
import itertools
import os
import sys
import traceback

import numpy as np
import torch

from sevi.envs.base import Env

IMAGE = 128


def broken_rules(force, slip, tilt, limits):
    """Newtons, metres and radians against the limits in the task's config file."""
    return {"too_much_force": force > limits.max_force, "part_slipped": slip > limits.max_slip or tilt > limits.max_tilt}


def stop_on_error(*error):
    """Isaac Sim would keep a failed program running forever."""
    traceback.print_exception(*error)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)


class AssemblyEnv(Env):
    """Action (4): xyz motion of the gripper target and turn about the vertical axis, all in [-1, 1], measured from the
    hand. The gripper stays closed and points down.
    State (19), as in the paper's USB task: hand position and rotation, linear and angular velocity, finger opening,
    force and torque at the wrist. The position of the socket is not in the state. It has to be seen, unless `socket_in_state`
    adds 3 values: the way from the socket's opening to the tip of the part, off by about `socket_error` in each direction.
    How the part sits in the gripper is measured once, at the start. If it slips later, only the cameras show it."""

    cameras = ("front", "wrist")
    state_dim, action_dim = 19, 4

    def __init__(self, cfg):
        self.cfg, self.max_steps = cfg, cfg.max_steps
        self.state_dim = 22 if cfg.socket_in_state else 19
        self.rng = np.random.default_rng(cfg.seed)
        from isaaclab.app import AppLauncher

        # Isaac Sim has to start before anything else of Isaac Lab is imported.
        self.app = AppLauncher(argparse.Namespace(headless=not cfg.get("viewer"), enable_cameras=True)).app
        sys.excepthook = stop_on_error
        import isaaclab.sim as sim_utils
        import isaaclab_tasks  # noqa: F401  registers the tasks
        from isaaclab.sensors import TiledCamera, TiledCameraCfg
        from isaaclab.utils import math
        from isaaclab_tasks.direct.factory.factory_env import FactoryEnv
        from isaaclab_tasks.direct.factory.factory_utils import get_held_base_pose
        from isaaclab_tasks.utils import parse_env_cfg

        self.math, self.held_base = math, get_held_base_pose

        class SensingEnv(FactoryEnv):
            """Adds cameras and reads the wrist force at every physics step. `peak` is the largest since it was last set to 0."""

            smooth, peak = None, 0.0

            def _setup_scene(self):
                super()._setup_scene()
                for name, camera in cameras.items():  # Only now is there a hand to attach a camera to.
                    self.scene.sensors[name] = TiledCamera(camera)

            def _compute_intermediate_values(self, dt):
                super()._compute_intermediate_values(dt)
                wrench = self._robot.root_physx_view.get_link_incoming_joint_force()[0, self._robot.body_names.index("force_sensor")]
                self.smooth = wrench.clone() if self.smooth is None else 0.25 * wrench + 0.75 * self.smooth
                self.peak = max(self.peak, self.smooth[:3].norm().item())

        c = parse_env_cfg(cfg.id, device=cfg.get("physics", "cpu"), num_envs=1)
        c.seed = cfg.seed
        c.episode_length_s = 1e6  # SEVI decides when an episode ends.
        c.rerender_on_reset = True
        c.sim.render_interval = c.decimation  # One picture per action, not one per physics step.
        c.ctrl.ema_factor = 1.0  # No smoothing over time: a zero action stops the arm.
        c.ctrl.pos_action_threshold = [cfg.max_translation] * 3
        c.ctrl.pos_action_bounds = [0.1] * 3
        c.ctrl.rot_action_threshold = [cfg.max_turn] * 3
        c.ctrl.default_task_prop_gains = [cfg.stiffness] * 3 + [30.0] * 3
        c.obs_rand.fixed_asset_pos = [cfg.socket_error] * 3
        c.task.fixed_asset_init_pos_noise = list(cfg.socket_noise)
        c.task.hand_init_pos_noise = list(cfg.hand_noise)
        c.task.unidirectional_rot = False  # Isaac Lab's nut turns by itself at a zero action. Here zero means stop.

        def camera(path, offset, size=IMAGE):
            spawn = sim_utils.PinholeCameraCfg(focal_length=24.0, horizontal_aperture=20.0, clipping_range=(0.01, 3.0))
            return TiledCameraCfg(prim_path=path, width=size, height=size, data_types=["rgb"], spawn=spawn, offset=offset)

        Offset = TiledCameraCfg.OffsetCfg
        tilt = np.radians(cfg.get("wrist_tilt", 25)) / 2
        cameras = {
            "front": camera("/World/envs/env_.*/front_cam", Offset(pos=(1.0, 0.3, 0.3), convention="world")),
            "wrist": camera("/World/envs/env_.*/Robot/panda_hand/wrist_cam", Offset(pos=(0.065, 0.0, 0.02), rot=(np.cos(tilt), 0.0, -np.sin(tilt), 0.0), convention="ros")),
        }
        if cfg.get("video"):  # A larger picture for videos. Policies do not get it.
            cameras["video"] = camera("/World/envs/env_.*/video_cam", Offset(pos=(1.0, 0.3, 0.3), convention="world"), size=480)
        self.env = SensingEnv(c)
        # The gear's shaft begins 5 mm below the point that Isaac Lab calls its tip. Its neighbours reach up to that point.
        self.below = 0.005 if self.env.cfg_task.name == "gear_mesh" else 0.0
        self.above = 0.006 + self.below  # where the scripts line up
        self.damping = torch.tensor([[cfg.damping] * 3 + [1.0] * 3], device=self.env.device)
        eye, target = (torch.tensor([x], device=self.env.device) + self.env.scene.env_origins for x in ((0.78, 0.13, 0.16), (0.6, 0.0, 0.06)))
        for name in cameras.keys() - {"wrist"}:
            self.env.scene[name].set_world_poses_from_view(eye, target)

    # ------------------------------------------------------------------ interface
    def reset(self):
        with torch.inference_mode():
            self.env.reset()
        self.t = 0
        self.env.task_deriv_gains = self.env.task_deriv_gains * self.damping
        self.env.smooth, self.env.peak = None, 0.0
        self._apply(np.zeros(4))
        self.grip, e = self._part_in_hand(), self.env
        self.tip, _ = self.math.subtract_frame_transforms(e.fingertip_midpoint_pos, e.fingertip_midpoint_quat, self._bottom())
        self.env.peak = 0.0
        return self._obs()

    def step(self, action):
        self.t += 1
        before = self._potential()
        self.env.peak = 0.0
        self._apply(np.clip(action, -1, 1))
        violations = [name for name, happened in self.violations().items() if happened]
        unsafe = bool(violations)
        success = not unsafe and self.success()
        # Isaac Lab's reward terms, paid once for getting there, as in Block Plucking.
        after = 0.0 if unsafe or success else self._potential()
        reward = float(10.0 * success - 10.0 * unsafe + self.cfg.progress_discount * after - before)
        info = {"success": success, "unsafe": unsafe, "violations": violations}
        return self._obs(), reward, unsafe or success or self.t >= self.max_steps, info

    def close(self):
        self.env.close()
        self.app.close()

    # ------------------------------------------------------------------ rules
    def success(self):
        nut = self.env.cfg_task.name == "nut_thread"
        return bool(self.env._get_curr_successes(self.env.cfg_task.success_threshold, check_rot=nut)[0])

    def violations(self):
        return broken_rules(self.env.peak, *self.slip(), self.cfg)

    def slip(self):
        """How far the part has moved (metres) and tilted (radians) in the gripper since the start."""
        (p0, q0), (p, q) = self.grip, self._part_in_hand()
        return (p - p0).norm().item(), self.math.quat_error_magnitude(q0[None], q[None]).item()

    def _part_in_hand(self):
        e = self.env
        p, q = self.math.subtract_frame_transforms(e.fingertip_midpoint_pos, e.fingertip_midpoint_quat, e.held_pos, e.held_quat)
        return p[0].clone(), q[0].clone()

    def _potential(self):
        terms, _ = self.env._get_factory_rew_dict(self.env._get_curr_successes(self.env.cfg_task.success_threshold))
        return sum(terms[k][0].item() for k in ("kp_baseline", "kp_coarse", "kp_fine", "curr_engaged"))

    # ------------------------------------------------------------------ simulator access
    def _apply(self, action):
        a = torch.zeros(1, 6, device=self.env.device)
        a[0, [0, 1, 2, 5]] = torch.as_tensor(np.asarray(action), dtype=torch.float32, device=self.env.device)
        with torch.inference_mode():
            self.env.step(a)

    def _obs(self):
        e = self.env
        images = {k: e.scene[k].data.output["rgb"][0, ..., :3].cpu().numpy().astype(np.uint8).copy() for k in self.cameras}
        state = [e.fingertip_midpoint_pos[0], self._rotation(), e.fingertip_midpoint_linvel[0], e.fingertip_midpoint_angvel[0], e.joint_pos[0, 7:8], e.smooth]
        if self.cfg.socket_in_state:
            tip, _ = self.math.combine_frame_transforms(e.fingertip_midpoint_pos, e.fingertip_midpoint_quat, self.tip)
            state.append((tip - e.fixed_pos_obs_frame - e.init_fixed_pos_obs_noise)[0])
        return {**images, "state": torch.cat(state).cpu().numpy().astype(np.float32)}

    def _rotation(self):
        """Of the hand, relative to "pointing straight down"."""
        down = torch.tensor([[0.0, 1.0, 0.0, 0.0]], device=self.env.device)
        turned = self.math.quat_mul(self.env.fingertip_midpoint_quat, self.math.quat_conjugate(down))
        return self.math.axis_angle_from_quat(self.math.quat_unique(turned))[0]

    def _yaw(self):
        return self._rotation()[2].item()

    # ------------------------------------------------------------------ scripts, they know where the socket is
    def _error(self):
        """From the bottom of the held part to where it first touches when it is in line: the centre of the socket's
        opening, or the top of the gear's shaft or of the bolt. In metres. Its last value is positive once the part is in."""
        error = (self.env.fixed_pos_obs_frame - self._bottom())[0].cpu().numpy()
        return error - [0, 0, self.below]

    def _force(self):
        return self.env.smooth[:3].norm().item()

    def _bottom(self):
        e = self.env
        return self.held_base(e.held_pos, e.held_quat, e.cfg_task.name, e.cfg_task.fixed_asset_cfg, 1, e.device)[0]

    def _move(self, offset, tol, steps, speed=1.0):
        """Bring the tip of the part to `offset` from the opening."""
        for _ in range(steps):
            error = self._error() + offset
            if np.linalg.norm(error) < tol:
                return
            command = 2.0 * error / self.cfg.max_translation
            yield np.append(command / max(1.0, np.abs(command).max() / speed), 0.0)

    def _insert(self, offset=(0.0, 0.0), speed=0.5, steps=60):
        """Straight down, while keeping the part over the opening. A nut is turned once it touches the bolt. A gear is
        pressed more gently once its teeth are near those of its neighbours, and turned until they fit. It turns towards
        the middle of the wrist's range: near the end of that range the hand jams."""
        task, way, reach = self.env.cfg_task.name, 0.0, 0.4 if self.env.cfg_task.name == "gear_mesh" else 1.0
        for _ in range(steps):
            error = self._error()
            down, turn = speed, 0.0
            if task == "nut_thread" and error[2] > -0.001:
                turn = -1.0
            if task == "gear_mesh" and error[2] > 0.007:
                down, yaw = min(speed, 0.15), self._yaw()
                if way == 0.0 or yaw * way > 0.7:
                    way = -np.sign(yaw)
                if error[2] < 0.0115 and self.env.fingertip_midpoint_linvel[0, 2] > -0.01:  # Teeth on teeth.
                    turn = 0.3 * way  # Turning faster makes the gear slip in the gripper.
            yield np.array([*np.clip(3.0 * (error[:2] + offset) / self.cfg.max_translation, -reach, reach), -down, turn])

    def expert(self):
        """Line up where the policy believes the opening is, go down gently, and feel the way in from there. An expert that
        always hits the opening would never show the policy what to do on the rim."""
        believed = self.env.init_fixed_pos_obs_noise[0].cpu().numpy() * [1, 1, 0] if self.cfg.socket_in_state else np.zeros(3)
        yield from self._move(believed + [0, 0, self.above], 0.0012, 50)
        for action in self._insert(believed[:2], self.cfg.press, self.max_steps):
            if self._error()[2] > -0.0008 or self._force() > 1.0:  # Touching, or already in.
                break
            yield action
        yield from self._insert(speed=self.cfg.press, steps=self.max_steps)

    def attempt(self):
        """A try of random quality, from clean to clumsy: beside the opening, too fast or shaky."""
        clumsy = self.rng.uniform(0, 1)
        angle, beside = self.rng.uniform(-np.pi, np.pi), 0.012 * clumsy * self.rng.random()
        offset, speed, shake = beside * np.array([np.cos(angle), np.sin(angle)]), 0.3 + 0.7 * clumsy * self.rng.random(), 0.6 * clumsy * self.rng.random()
        wobble = np.zeros(3)
        for action in itertools.chain(self._move(np.array([*offset, self.above]), 0.002, 50, speed=1.0), self._insert(offset, speed, steps=self.max_steps)):
            wobble = 0.8 * wobble + 0.6 * self.rng.normal(size=3)
            yield action + np.append(shake * wobble, 0.0)

    def near_failure(self):
        """Come down beside the opening, so that the part is about to press on the rim."""
        angle, beside = self.rng.uniform(-np.pi, np.pi), self.rng.uniform(0.003, 0.009)
        self.beside, self.speed = beside * np.array([np.cos(angle), np.sin(angle)]), self.rng.uniform(0.4, 1.0)
        yield from self._move(np.array([*self.beside, self.above]), 0.002, 50)
        for action in self._insert(self.beside, self.speed):
            if self._error()[2] > -0.003:
                return
            yield action

    def fail(self):
        yield from self._insert(self.beside, self.speed)

    def recover(self, steps=12):
        """Straight up, away from the socket."""
        for _ in range(steps):
            if self._error()[2] < -0.015:
                return
            yield np.array([0.0, 0.0, 0.8, 0.0])

    RESCUES = ("finish",)

    def rescue(self, way="finish"):
        yield from self.recover()
        yield from self.expert()
