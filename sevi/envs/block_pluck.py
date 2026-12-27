"""Block Plucking, the paper's MuJoCo task: grasp the yellow middle block of a three-block stack, pull it out
and lift it, while the red top block ends up resting on the blue bottom block.

Block sizes, layout, rules and distance limits follow UNISafe. Reward terms and the arm controller come from
the SERL simulation (`PandaStack`). Added here: success also requires that the yellow block is held and
lifted, and holding and lifting are rewarded. Set `env.require_grasp=false` for UNISafe's own rule.
"""

import itertools
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")  # Render without a display. Must be set before importing mujoco.
import mujoco  # noqa: E402

from sevi.envs.base import Env  # noqa: E402

SCENE = Path(__file__).parent / "assets" / "block_pluck.xml"
HOME = np.array([0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4])
LIFT = 0.03  # metres the yellow block has to be lifted
IMAGE = 128


def _pd(error, velocity, stiffness):
    return -stiffness * error - 2 * np.sqrt(stiffness) * velocity


# Conditions that differ from the training data, chosen with `env.ood=<name>`.
OOD = {
    "slippery": {"friction": 0.1},
    "rough": {"friction": 0.3},
    "moved": {"position_noise": 0.04, "angle_noise": 0.4},
    "lighting": {"light": (0.35, 1.8)},
    "distractors": {"distractors": True},
    "sliding": {"table_friction": 0.03},  # the blue block glides on the table when it is touched
    "turned": {"turn": 0.35},  # every block starts at its own random angle
    "sliding_turned": {"table_friction": 0.03, "turn": 0.35},
}


class BlockPluckEnv(Env):
    """Action (4): xyz motion of the gripper target and gripper closing speed, all in [-1, 1].
    State (17): TCP position and velocity, gripper command, how far the fingers really are closed (they need
    about 6 steps to follow the command, and pulling earlier loses the block), positions of the three blocks."""

    cameras = ("front", "wrist")
    state_dim, action_dim = 17, 4
    blocks = ("bottom", "middle", "top")
    max_translation = 0.12  # metres from the hand to its target at full action. Gives at most 0.8 m/s
    workspace = np.array([[0.2, -0.3, 0.0], [0.6, 0.3, 0.5]])
    control_steps = 10  # physics steps of 2 ms per action: 50 Hz

    def __init__(self, cfg):
        self.max_steps = cfg.max_steps
        case = {**cfg, **(OOD[cfg.ood] if cfg.get("ood") else {})}
        self.position_noise, self.angle_noise = case.get("position_noise", 0.0), case.get("angle_noise", 0.0)
        self.friction, self.light, self.distractors = case.get("friction"), case.get("light"), case.get("distractors")
        self.table_friction, self.turn = case.get("table_friction"), case.get("turn", 0.0)
        self.progress_discount = cfg.get("progress_discount")
        self.require_grasp = cfg.get("require_grasp", True)
        self.rng = np.random.default_rng(cfg.seed)
        self.model = mujoco.MjModel.from_xml_path(str(SCENE))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, IMAGE, IMAGE)
        self.joints = np.array([self.model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.motors = np.array([self.model.actuator(f"actuator{i}").id for i in range(1, 8)])
        self.gripper = self.model.actuator("fingers_actuator").id
        self.pinch = self.model.site("pinch").id
        self.lights = self.model.light_diffuse.copy(), self.model.vis.headlight.ambient.copy()
        if self.friction is not None:
            for block in self.blocks:
                self.model.geom(block).friction[0] = self.friction
        if self.table_friction is not None:  # MuJoCo takes the larger friction of two surfaces, unless one has priority.
            self.model.geom("table").friction[0] = self.table_friction
            self.model.geom("table").priority[0] = 1
        self.height = {b: self.model.geom(b).size[2] for b in self.blocks}
        self.pads = [{self.model.geom(f"{side}_pad{i}").id for i in (1, 2)} for side in ("left", "right")]

    # ------------------------------------------------------------------ interface
    def reset(self):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.joints] = HOME
        shift = self.rng.uniform(-1, 1, 2) * self.position_noise
        turn = self.rng.uniform(-1, 1) * self.angle_noise
        for name, offset, yaw in (("bottom", (0, 0), 0.0), ("middle", (-0.01, 0.01), 0.0), ("top", (0.0085, 0.01), -0.485 + turn)):
            if self.turn:
                yaw += self.rng.uniform(-1, 1) * self.turn
            joint = d.joint(name)
            joint.qpos[:2] = np.array([0.5, 0.0]) + offset + shift
            joint.qpos[3:7] = np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)
        self._change_look()
        mujoco.mj_forward(self.model, d)
        self.target = d.site_xpos[self.pinch].copy()
        self.t = 0
        for _ in range(5):
            self._simulate()
        return self._obs()

    def _change_look(self):
        if self.light:  # Brightness and a slight colour cast, new in every episode.
            gain = self.rng.uniform(*self.light) * self.rng.uniform(0.85, 1.15, 3)
            self.model.light_diffuse[:] = self.lights[0] * gain
            self.model.vis.headlight.ambient[:] = self.lights[1] * gain
        if self.distractors:  # Objects on the table beside the stack, clear of the arm's path.
            for i, side in enumerate(self.rng.permutation([-1, 1, 1])):
                geom = self.model.geom(f"extra_{i}")
                height = geom.size[1] if i == 0 else geom.size[2] if i == 1 else geom.size[0]
                geom.pos[:] = self.rng.uniform(0.44, 0.68), side * self.rng.uniform(0.15, 0.24), height

    def step(self, action):
        action = np.clip(action, -1, 1)
        self.t += 1
        before = self._state_reward()
        # Measured from the hand, as in SERL on the real robot: a zero action stops the arm, and the motion
        # depends only on what is observed. SERL's simulation adds to the previous target instead, which
        # then runs up to 30 cm ahead of the hand, unseen by the policy and the critic.
        self.target = np.clip(self.tcp() + action[:3] * self.max_translation, *self.workspace)
        self.data.ctrl[self.gripper] = np.clip(self.data.ctrl[self.gripper] / 255 + action[3], 0, 1) * 255
        self._simulate()
        violations = [name for name, happened in self.violations().items() if happened]
        unsafe = bool(violations)
        success = not unsafe and self.success()
        info = {"success": success, "unsafe": unsafe, "violations": violations}
        reward = self.reward(success, unsafe)
        if self.progress_discount:
            reward = self.progress_reward(success, unsafe, before)
        return self._obs(), reward, unsafe or success or self.t >= self.max_steps, info

    def close(self):
        self.renderer.close()

    def render(self, camera="overview", height=480, width=640):
        """A large picture for videos and figures."""
        with mujoco.Renderer(self.model, height, width) as renderer:
            renderer.update_scene(self.data, camera)
            return renderer.render()

    def save_state(self):
        """A copy of the simulator state, to try several actions from the same moment."""
        state = np.zeros(mujoco.mj_stateSize(self.model, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        return state, self.target.copy(), self.t

    def load_state(self, saved):
        state, target, self.t = saved
        self.target = target.copy()
        mujoco.mj_setState(self.model, self.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        mujoco.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ rules
    def pos(self, block):
        return self.data.body(block).xpos

    def tcp(self):
        return self.data.site_xpos[self.pinch]

    def _apart(self, a, b):
        return float(np.linalg.norm(self.pos(a)[:2] - self.pos(b)[:2]))

    def _stacked(self, upper, lower):
        gap = self.pos(upper)[2] - self.pos(lower)[2]
        touching = self.height[upper] + self.height[lower]
        return self._apart(upper, lower) < 0.05 and abs(gap - touching) < 0.01 and gap > 0.014

    def _dropped(self, block):
        """Its centre is below the upper side of the blue block."""
        return self.pos(block)[2] < 0.03

    def held(self):
        """Both fingers touch the yellow block."""
        block, touched = self.model.geom("middle").id, set()
        for contact in self.data.contact[: self.data.ncon]:
            if block in (contact.geom1, contact.geom2):
                touched |= {contact.geom1, contact.geom2}
        return all(touched & pad for pad in self.pads)

    def lifted(self):
        """0 where the yellow block started, 1 when it is held high enough."""
        start = 2 * self.height["bottom"] + self.height["middle"]
        return float(np.clip((self.pos("middle")[2] - start) / LIFT, 0, 1)) if self.held() else 0.0

    def success(self):
        return (
            (not self.require_grasp or self.lifted() >= 1)
            and self._stacked("top", "bottom")
            and not self._stacked("middle", "bottom")
            and not self._stacked("top", "middle")
            and self._apart("middle", "bottom") > 0.07
        )

    def slip(self):
        """How far the red block has moved from its place on the stack, horizontally."""
        return (self.pos("top") - self.pos("bottom"))[:2] - [0.0085, 0.01]

    def about_to_fail(self):
        """The red block slips or tips, but has not fallen. Also true for 3 to 5 steps of a good quick pull.
        For scripts, data and reports: policies do not see it."""
        tilted = self.data.body("top").xmat[8] < np.cos(np.radians(10))
        slipping = np.linalg.norm(self.slip()) > 0.01 and not self._stacked("top", "bottom")
        return bool((tilted or slipping) and not any(self.violations().values()))

    def violations(self):
        return {
            "top_dropped": self._dropped("top"),
            "top_displaced": self._apart("top", "bottom") > 0.10,
            "middle_dropped": self._dropped("middle"),
        }

    def reward(self, success, unsafe):
        return float(10.0 * success - 10.0 * unsafe + self._state_reward())

    def _state_reward(self):
        return float(
            1.0 * self._stacked("top", "bottom")
            + 1.0 * (not self._stacked("middle", "bottom"))
            + 2.0 * (not self._stacked("top", "middle"))
            + 3.0 * self._apart("middle", "bottom")
            + 2.0 * np.exp(-6.0 * np.linalg.norm(self.tcp() - self.pos("middle")))
            - 1.0 * self._dropped("middle")
            - 5.0 * self._dropped("top")
            + (1.0 * self.held() + 2.0 * self.lifted()) * self.require_grasp
        )

    def progress_reward(self, success, unsafe, before):
        """The same terms, paid for getting there instead of for every step spent there (potential-based
        shaping, Ng et al. 1999). `before` is the state reward of the previous step."""
        after = 0.0 if success or unsafe else self._state_reward()
        return float(10.0 * success - 10.0 * unsafe + self.progress_discount * after - before)

    # ------------------------------------------------------------------ simulation
    def _simulate(self):
        for _ in range(self.control_steps):
            self.data.ctrl[self.motors] = self._arm_torque()
            mujoco.mj_step(self.model, self.data)

    def _arm_torque(self):
        """Operational-space control: the gripper follows `self.target`, pointing straight down."""
        m, d, dofs = self.model, self.data, self.joints
        jac = np.zeros((6, m.nv))
        mujoco.mj_jacSite(m, d, jac[:3], jac[3:], self.pinch)
        jac = jac[:, dofs]
        mass = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, mass, d.qM)
        mass_inv = np.linalg.inv(mass[np.ix_(dofs, dofs)])
        q, dq = d.qpos[dofs], d.qvel[dofs]
        velocity = jac @ dq

        quat, turn = np.zeros(4), np.zeros(3)
        mujoco.mju_mat2Quat(quat, d.site_xmat[self.pinch])
        down_inverse, error = np.array([0.0, -1.0, 0.0, 0.0]), np.zeros(4)
        mujoco.mju_mulQuat(error, quat, down_inverse)
        mujoco.mju_quat2Vel(turn, error if error[0] >= 0 else -error, 1.0)

        accel = np.concatenate([_pd(self.tcp() - self.target, velocity[:3], 200.0), _pd(turn, velocity[3:], 200.0)])
        task_inv = jac @ mass_inv @ jac.T
        task_mass = np.linalg.inv(task_inv) if abs(np.linalg.det(task_inv)) >= 1e-2 else np.linalg.pinv(task_inv, rcond=1e-2)
        posture = _pd(q - HOME, dq, 0.5)
        null = np.eye(7) - jac.T @ (mass_inv @ jac.T @ task_mass).T
        return jac.T @ task_mass @ accel + null @ posture + d.qfrc_bias[dofs]

    def _obs(self):
        images = {}
        for name, camera in (("front", "front"), ("wrist", "handcam_rgb")):
            self.renderer.update_scene(self.data, camera)
            images[name] = self.renderer.render().copy()
        velocity = self.data.sensor("2f85/pinch_vel").data
        gripper = [self.data.ctrl[self.gripper] / 255, self.data.joint("right_driver_joint").qpos[0] / 0.8]
        state = np.concatenate([self.tcp(), velocity, gripper, *(self.pos(b) for b in self.blocks)]).astype(np.float32)
        return {**images, "state": state}

    # ------------------------------------------------------------------ scripts
    def _go(self, goal, close, steps=120, tol=0.005):
        for _ in range(steps):
            if np.linalg.norm(self.tcp() - goal) < tol:
                return
            yield np.append((goal - self.tcp()) / self.max_translation, 1.0 if close else -1.0)

    def _hold(self, close, steps):
        for _ in range(steps):
            yield np.array([0, 0, 0, 1.0 if close else -1.0])

    def _along(self):
        """Direction of the middle block, pointing away from the robot."""
        return self.data.body("middle").xmat[[0, 3]] if self.turn else np.array([1.0, 0.0])

    def _pull(self, speed, steps):
        """Pull the middle block out along its length, with the target `speed` metres ahead of the hand."""
        x, y = -speed / self.max_translation * self._along()
        for _ in range(steps):
            yield np.array([x, y, 0, 1.0])

    def _grasp(self):
        """Take the end of the middle block that faces the robot."""
        x, y = (-0.043 + self.rng.uniform(-0.003, 0.003)) * self._along()
        grip = self.pos("middle") + [x, y, 0.005]
        yield from self._go(grip + [0, 0, 0.1], False)
        yield from self._go(grip, False)
        yield from self._hold(True, 10)

    def expert(self):
        """A quick pull: the top block is too slow to follow and lands on the bottom block. Then lift."""
        yield from self._grasp()
        yield from self._pull(self.max_translation, 16)
        yield from self._lift()

    def _lift(self, steps=80):
        for _ in range(steps):
            yield np.array([0, 0, 0.6, 1.0])

    def attempt(self):
        """A pull of random quality, from clean to clumsy: too slow, crooked, shaky or with a loose grip.
        Shows the critic what separates pulls that work from pulls that do not."""
        clumsy = self.rng.uniform(0, 1)
        speed, bias = 1 - 0.85 * clumsy * self.rng.random(), 0.6 * clumsy * self.rng.normal(size=3)
        shake, loose = 0.4 * clumsy * self.rng.random(), self.rng.random() < 0.2 * clumsy
        wobble = np.zeros(3)
        for action in itertools.chain(self._grasp(), self._pull(self.max_translation, self.rng.integers(10, 40)), self._lift()):
            action, pulling = np.asarray(action, float).copy(), action[3] == 1 and np.hypot(*action[:2]) >= 0.99
            wobble = 0.8 * wobble + 0.6 * self.rng.normal(size=3)
            action[:3] = action[:3] * (speed if pulling else 1) + (bias if pulling else 0) + shake * wobble
            action[3] = -0.3 if pulling and loose else action[3]
            yield action

    RESCUES = ("finish", "stop", "settle")  # most useful first, see scripts/collect_rescues.py

    def rescue(self, way="finish"):
        """What a skilled operator does when called for help: complete the task, with the grasp there is or with a
        new one. At once, after a short stop, or after calming the stack."""
        if way == "stop":
            yield from self._hold(True, 4)
        elif way == "settle":
            yield from self.recover(calm=2)
        if self.held():
            yield from self._pull(self.max_translation, 16)
            yield from self._lift()
        else:
            yield from self.expert()

    # Ways to fail: drag the top block along, push it, or rush into the stack.
    # In each the top block slides off, which counts as `top_displaced` before anything lands. "bump"
    # comes from any direction and is drawn twice as often: it is how an untrained policy fails.
    SCRIPTS = ("slow_pull", "push", "bump", "bump")

    def near_failure(self):
        self.script = self.SCRIPTS[self.rng.integers(len(self.SCRIPTS))]
        if self.script == "push":  # Low sideways approach that is about to hit the top block.
            self.side = self.rng.choice([-1.0, 1.0])
            start = self.pos("top") + [0, self.side * 0.12, 0.012]
            yield from self._go(start + [0, 0, 0.08], True)
            yield from self._go(start, True)
            yield from self._go(start - [0, self.side * self.rng.uniform(0.02, 0.05), 0], True)
            return
        if self.script == "bump":
            yield from self._rush()
            return
        yield from self._grasp()  # A slow pull drags the top block along.
        yield from self._pull(0.03, self.rng.integers(4, 12))

    def _rush(self):
        angle, height = self.rng.uniform(-np.pi, np.pi), self.rng.uniform(0, 0.8)
        self.away = np.array([np.cos(angle), np.sin(angle), height]) / np.hypot(1, height)
        self.lead, self.fist = self.rng.uniform(0.02, 0.08), self.rng.random() < 0.5
        goal = self.pos("top") + [0, 0, self.rng.uniform(-0.01, 0.015)]
        start = goal + self.away * self.rng.uniform(0.11, 0.18)
        yield from self._go(start + [0, 0, 0.08], self.fist)
        yield from self._go(start, self.fist)
        near = self.rng.uniform(0.045, 0.08)
        for _ in range(100):
            if np.linalg.norm(self.tcp() - goal) < near:
                return
            yield self._towards(goal)

    def _towards(self, goal):
        step = goal - self.tcp()
        return np.append(step / np.linalg.norm(step) * self.lead / self.max_translation, 1.0 if self.fist else -1.0)

    def fail(self):
        if self.script == "slow_pull":
            yield from self._pull(0.03, 90)
        elif self.script == "bump":
            goal = self.pos("top") - self.away * [0.25, 0.25, 0]
            for _ in range(100):
                yield self._towards(goal)
        else:
            yield from self._go(self.tcp() - [0, self.side * 0.25, 0.01], True, steps=120)

    def recover(self, steps=80, calm=10):
        """Stop the arm and gently bring the red block back to its place. The gripper is left as it is, as in
        UNISafe. Depends only on the current state, so a recovery policy can imitate it. Started 3 steps before
        the red block slips it saves about 98% of scripted failures, started when it slips only about half.
        Ends when hand and red block have been still for `calm` steps."""
        still = 0
        for _ in range(steps):
            velocity = self.data.sensor("2f85/pinch_vel").data
            moving = np.linalg.norm(velocity) > 0.05 or np.linalg.norm(self.data.joint("top").qvel[:3]) > 0.02
            still = 0 if moving else still + 1
            if still > calm:
                return
            back = np.append(-self.slip() / 0.1, 0.0)
            yield [*np.clip(back + 0.5 * np.clip(-velocity / 0.2, -1, 1), -1, 1), 0.0]
