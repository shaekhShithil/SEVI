import itertools

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from sevi.common import ROOT
from sevi.data import EpisodeRecorder, ReplayBuffer, buffer_from_episodes, load_episodes, save_episode
from sevi.esc import ESC, nig_nll
from sevi.filter import SafetyFilter, calibrate
from sevi.recovery import RecoveryPolicy
from sevi.rlpd import RLPD

CFG = OmegaConf.load(ROOT / "configs" / "default.yaml")
CAMERAS = ("wrist",)


class TinyBackbone(torch.nn.Module):
    """Stands in for ResNet-10 so that tests are fast and need no download."""

    out_shape = (3, 4, 4)
    mean = torch.zeros(1)

    def forward(self, img):
        return torch.nn.functional.adaptive_avg_pool2d(img.permute(0, 3, 1, 2).float() / 255, 4)


def make(cls, cfg, action_dim=2):
    torch.manual_seed(0)
    return cls(cfg, CAMERAS, 2, action_dim, TinyBackbone(), torch.device("cpu"))


def obs(x=0.0):
    return {"wrist": np.zeros((128, 128, 3), np.uint8), "state": np.full(2, x, np.float32)}


def episode(states, actions, unsafe_end):
    rec = EpisodeRecorder(obs(states[0]))
    for t, a in enumerate(actions):
        last = t == len(actions) - 1
        rec.add(a, obs(states[t + 1]), 0.0, last, last and unsafe_end)
    return rec.episode()


def test_nll_matches_student_t():
    z, m, nu, alpha, beta = (torch.tensor(v, dtype=torch.float64) for v in (0.7, -0.2, 1.3, 2.1, 0.8))
    scale = torch.sqrt(beta * (1 + nu) / (nu * alpha))
    expected = -torch.distributions.StudentT(2 * alpha, m, scale).log_prob(z)
    assert torch.allclose(nig_nll(z, m, nu, alpha, beta), expected)


def test_target_stops_at_violation_and_success():
    esc = make(ESC, CFG.esc)
    o = {k: torch.as_tensor(np.stack([v] * 3)) for k, v in obs().items()}
    y = esc.td_target(torch.tensor([1.0, 0.0, 0.0]), torch.tensor([1.0, 1.0, 0.0]), esc.features(o), torch.zeros(3, 2))
    assert y[0] == 1 and y[1] == 0 and 0 < y[2] < 1


@pytest.mark.parametrize("risk,epi,recovers", [(0.4, 0.4, False), (0.6, 0.4, True), (0.4, 0.6, True), (0.5, 0.0, True)])
def test_filter_gate(risk, epi, recovers):
    class FakeESC:
        def features(self, o):
            return o

        def predict(self, f, a):
            return torch.tensor([risk]), torch.tensor([epi])

    class FakeRecovery:
        def act(self, f):
            return -torch.ones(1, 2)

    gate = SafetyFilter(FakeESC(), FakeRecovery(), "cpu", tau_risk=0.5, tau_epi=0.5)
    action, info = gate.act(obs(), np.ones(2, np.float32))
    assert info["recovery"] is recovers
    assert np.allclose(action, -1 if recovers else 1)


def test_data_support_grows_with_distance_and_survives_saving():
    from sevi.support import DataSupport

    torch.manual_seed(0)
    data = torch.randn(2000, 4) @ torch.randn(4, 20)  # 4 real directions in 20 dimensions
    support = DataSupport(data[:1500], dim=4)
    usual = support(data[1500:]).median()
    assert 0.5 < usual < 2
    assert support(data[1500:] * 5).median() > 3 * usual
    again = DataSupport.from_state(support.state_dict())
    assert torch.equal(again(data[:10]), support(data[:10]))


def test_arm_only_recovery_leaves_the_gripper_to_the_task_policy():
    class FakeESC:
        def features(self, o):
            return o

        def predict(self, f, a):
            return torch.tensor([0.9]), torch.tensor([0.0])

    class FakeRecovery:
        def act(self, f):
            return -torch.ones(1, 4)

    gate = SafetyFilter(FakeESC(), FakeRecovery(), "cpu", tau_risk=0.5, arm_only=True)
    action, info = gate.act(obs(), np.full(4, 0.3, np.float32))
    assert info["recovery"] and np.allclose(action, [-1, -1, -1, 0.3])


def test_filter_holds_recovery_after_an_alarm():
    class FakeESC:
        risk = 0.9

        def features(self, o):
            return o

        def predict(self, f, a):
            return torch.tensor([self.risk]), torch.tensor([0.0])

    class FakeRecovery:
        def act(self, f):
            return -torch.ones(1, 2)

    gate = SafetyFilter(FakeESC(), FakeRecovery(), "cpu", tau_risk=0.5, hold=3)
    step = lambda: gate.act(obs(), np.ones(2, np.float32))[1]["recovery"]
    assert step()
    gate.esc.risk = 0.1
    assert [step() for _ in range(3)] == [True, True, False]
    gate.esc.risk = 0.9
    step(), gate.reset()
    gate.esc.risk = 0.1
    assert not step()


def test_buffer_transitions_survive_wraparound():
    buffer = ReplayBuffer(23, "cpu")
    x = 0
    for length in (5, 7, 3, 9, 4, 8):
        buffer.start_episode(obs(x), 2)
        for t in range(length):
            x += 1
            buffer.add(np.full(2, x), obs(x), 0.0, t == length - 1, False)
        buffer.end_episode()
        x += 100
    batch = buffer.sample(500)
    s, a, s2, a2 = (batch[k]["state"][:, 0] if "obs" in k else batch[k][:, 0] for k in ("obs", "action", "next_obs", "next_action"))
    assert torch.equal(s + 1, s2) and torch.equal(a, s2)
    assert torch.equal(a2, torch.where(batch["terminal"].bool(), a, a + 1))


def test_episode_file_roundtrip(tmp_path):
    ep = episode([0, 1, 2], np.ones((2, 2)), True)
    save_episode(tmp_path / "x.h5", ep), save_episode(tmp_path / "x.h5", ep)
    loaded = load_episodes(tmp_path / "x.h5")
    assert len(loaded) == 2 and np.array_equal(loaded[1]["obs"]["state"], ep["obs"]["state"])
    assert loaded[0]["unsafe"].tolist() == [0, 1]


@pytest.fixture(scope="module")
def trained_esc():
    """State moves from 0 to 1 in four steps. Action +1 ends in a violation, action -1 in success."""
    rng = np.random.default_rng(0)
    episodes = []
    for i in range(60):
        unsafe = i % 2 == 0
        a = np.full((4, 2), 1.0 if unsafe else -1.0) + rng.normal(0, 0.1, (4, 2))
        episodes.append(episode(np.linspace(0, 1, 5) + rng.normal(0, 0.02, 5), a, unsafe))
    esc = make(ESC, OmegaConf.merge(CFG.esc, {"lr": 1e-3, "tau": 0.05}))
    buffer = buffer_from_episodes(episodes[:40], "cpu")
    np.random.seed(0)
    for _ in range(800):
        esc.update(buffer.sample(48, CFG.esc.pos_fraction))
    return esc, episodes


def predict(esc, state, action):
    o = {k: torch.as_tensor(v).unsqueeze(0) for k, v in obs(state).items()}
    return [v.item() for v in esc.predict(esc.features(o), torch.full((1, 2), float(action)))]


def test_esc_learns_risk(trained_esc):
    esc, _ = trained_esc
    assert predict(esc, 0.5, 1)[0] > 0.8 and predict(esc, 0.5, -1)[0] < 0.2


@pytest.mark.xfail(reason="Known limitation: evidential uncertainty need not grow for unseen actions between seen ones.")
def test_uncertainty_is_higher_off_data(trained_esc):
    esc, _ = trained_esc
    seen = max(predict(esc, s, a)[1] for s in (0.2, 0.5, 0.8) for a in (-1, 1))
    assert predict(esc, 0.5, 0)[1] > seen


def test_calibration_separates(trained_esc):
    esc, episodes = trained_esc
    tau_risk, tau_epi, rates = calibrate(esc, episodes[40:], "cpu")
    assert rates["balanced_accuracy"] > 0.95 and 0 < tau_risk < 1 and np.isfinite(tau_epi)


def test_calibration_keeps_the_false_alarm_budget(monkeypatch):
    import sevi.filter as f

    risks = [*np.arange(0.1, 0.9, 0.1), 0.95, 0.95]  # Eight safe episodes, two unsafe ones
    peaks = np.array([(r, 1.0) for r in risks]), np.array([False] * 8 + [True] * 2)
    monkeypatch.setattr(f, "episode_peaks", lambda *args: peaks)
    for budget in (0.0, 0.25, 0.5):
        tau_risk, _, _ = f.calibrate(None, None, None, false_alarms=budget)
        assert (peaks[0][:8, 0] >= tau_risk).mean() <= budget
    assert tau_risk < 0.6


def test_caught_in_time_penalises_alarms_on_safe_episodes(monkeypatch):
    import sevi.filter as f

    def score(safe_peaks):
        peaks = np.array([(r, 0.0) for r in [*safe_peaks, 0.6, 0.6]]), np.array([False] * 4 + [True] * 2)
        monkeypatch.setattr(f, "episode_peaks", lambda *args: peaks)
        return f.caught_in_time(None, None, None)

    assert score([0.1, 0.1, 0.2, 0.9]) == 1.0
    assert score([0.8, 0.8, 0.9, 0.9]) == 0.0


def test_recovery_prefers_low_risk(trained_esc):
    esc, episodes = trained_esc
    policy = make(RecoveryPolicy, OmegaConf.merge(CFG.recovery, {"lr": 1e-3, "tau": 0.05}))
    buffer = buffer_from_episodes([e for e in episodes if not e["unsafe"].any()], "cpu")
    for _ in range(300):
        policy.update(buffer.sample(64), esc)
    o = {k: torch.as_tensor(v).unsqueeze(0) for k, v in obs(0.5).items()}
    assert policy.act(esc.features(o)).max() < -0.5


def test_rlpd_updates_and_restores():
    cfg = OmegaConf.merge(CFG.rlpd, {"n_critics": 3})
    policy, other = make(RLPD, cfg), make(RLPD, cfg)
    batch = buffer_from_episodes([episode([0, 1, 2], np.ones((2, 2)) * 0.5, False)], "cpu").sample(8)
    info = policy.update([batch, batch])
    assert all(np.isfinite(v) for v in info.values())
    other.load_state_dict(policy.state_dict())
    assert np.allclose(policy.act(obs(), True), other.act(obs(), True))


def test_camera_order_does_not_matter():
    """Data files list cameras alphabetically, environments in any order."""
    a = ESC(CFG.esc, ("wrist", "side"), 2, 2, TinyBackbone(), torch.device("cpu"))
    b = ESC(CFG.esc, ("side", "wrist"), 2, 2, TinyBackbone(), torch.device("cpu"))
    b.load_state_dict(a.state_dict())
    o = {"wrist": torch.zeros(1, 128, 128, 3), "side": torch.full((1, 128, 128, 3), 255.0), "state": torch.zeros(1, 2)}
    assert torch.equal(a.predict(a.features(o), torch.zeros(1, 2))[0], b.predict(b.features(o), torch.zeros(1, 2))[0])


def test_auroc():
    from sevi.tune import auroc

    unsafe = np.array([True, True, False, False])
    assert auroc(np.array([0.9, 0.8, 0.2, 0.1]), unsafe) == 1.0
    assert auroc(np.array([0.5, 0.5, 0.5, 0.5]), unsafe) == 0.5


def test_violation_window_stays_inside_the_episode():
    from sevi.data import ReplayBuffer

    buffer = ReplayBuffer(100, torch.device("cpu"))
    for start, length in ((0, 10), (50, 3)):  # The second episode is shorter than the window.
        buffer.start_episode({"state": np.full(1, start, np.float32)}, 1)
        for t in range(length):
            last = float(t == length - 1)
            buffer.add(np.zeros(1), {"state": np.full(1, start + t + 1, np.float32)}, 0.0, last, last)
        buffer.end_episode()
    seen = set(buffer.sample(2000, 1.0, 5)["obs"]["state"][:, 0].tolist())
    assert seen == {5.0, 6.0, 7.0, 8.0, 9.0, 50.0, 51.0, 52.0}


def test_vary_scene_changes_only_the_chosen_share():
    from sevi.networks import vary_scene

    img = torch.randint(0, 256, (400, 32, 32, 3), dtype=torch.uint8)
    assert torch.equal(vary_scene(img, 0.0), img)
    out = vary_scene(img, 0.5)
    changed = (out != img).flatten(1).any(1).float().mean()
    assert out.dtype == torch.uint8 and 0.35 < changed < 0.65


def test_block_pluck_rules():
    pytest.importorskip("mujoco")
    from sevi.envs.block_pluck import BlockPluckEnv

    env = BlockPluckEnv(OmegaConf.create({"max_steps": 300, "seed": 0}))
    obs = env.reset()
    assert obs["state"].shape == (env.state_dim,) and all(obs[c].shape == (128, 128, 3) for c in env.cameras)
    for _ in range(20):  # An idle robot neither fails nor succeeds.
        _, _, done, info = env.step(np.array([0, 0, 0, -1.0]))
    assert not done and not info["success"] and not info["unsafe"]
    for action in env.expert():
        _, reward, done, info = env.step(action)
        if done:
            break
    env.close()
    assert info["success"] and reward > 10


def test_block_pluck_success_needs_a_grasp():
    from sevi.envs.block_pluck import BlockPluckEnv

    env = BlockPluckEnv(OmegaConf.create({"max_steps": 300, "seed": 0}))
    env.reset()
    assert not env.held() and not env.about_to_fail()
    for action in env.expert():
        if env.step(action)[2]:
            break
    assert env.held() and env.lifted() == 1 and env.success()
    env.data.joint("middle").qpos[1] += 0.1  # Same picture, but the yellow block is no longer between the fingers.
    mujoco = pytest.importorskip("mujoco")
    mujoco.mj_forward(env.model, env.data)
    assert not env.held() and not env.success()
    env.require_grasp = False
    assert env.success()
    env.close()


def test_block_pluck_variations_can_be_solved():
    pytest.importorskip("mujoco")
    from sevi.envs.block_pluck import BlockPluckEnv

    yaw = lambda env, block: np.arctan2(env.data.body(block).xmat[3], env.data.body(block).xmat[0])
    for case, slides, turned in (("sliding", True, False), ("turned", False, True), ("sliding_turned", True, True)):
        env, solved = BlockPluckEnv(OmegaConf.create({"max_steps": 300, "seed": 0, "ood": case})), 0
        moved = []  # by the blue block, in metres. Differs from pull to pull
        for _ in range(3):  # The script is not perfect: it may miss one of the three.
            env.reset()
            start = env.pos("bottom").copy()
            assert (abs(yaw(env, "bottom")) > 0.001 and abs(yaw(env, "middle")) > 0.001) == turned
            for action in env.expert():
                _, _, done, info = env.step(action)
                if done:
                    break
            solved += info["success"]
            moved.append(np.linalg.norm(env.pos("bottom") - start))
        assert solved >= 2 and (max(moved) > 0.01 if slides else max(moved) < 0.002)
        env.close()


def test_block_pluck_recovery_saves_the_red_block_and_keeps_the_grasp():
    from sevi.envs.block_pluck import BlockPluckEnv

    env = BlockPluckEnv(OmegaConf.create({"max_steps": 300, "seed": 0}))
    env.SCRIPTS = ("slow_pull",)
    env.reset()
    states, slipped = [], None
    for action in itertools.chain(env.near_failure(), env.fail()):
        states.append(env.save_state())
        slipped = len(states) - 1 if slipped is None and env.about_to_fail() else slipped
        _, _, done, info = env.step(action)
        if done:
            break
    assert info["unsafe"] and slipped is not None  # Without recovery the red block falls.
    env.load_state(states[slipped - 3])
    grip = env.data.ctrl[env.gripper]
    for action in env.recover():
        _, _, done, info = env.step(action)
        assert not info["unsafe"]
    assert env.held() and env.data.ctrl[env.gripper] == grip
    env.close()


def test_block_pluck_rescue_completes_the_task_after_a_slow_pull():
    from sevi.envs.block_pluck import BlockPluckEnv

    env = BlockPluckEnv(OmegaConf.create({"max_steps": 300, "seed": 0}))
    env.SCRIPTS = ("slow_pull",)
    env.reset()
    for action in env.near_failure():
        env.step(action)
    assert env.held()
    state, solved = env.save_state(), []
    for way in env.RESCUES:
        env.load_state(state)
        for action in env.rescue(way):
            _, _, done, info = env.step(action)
            if done:
                break
        solved.append(info["success"])
    assert any(solved)
    env.close()


def test_a_filter_without_recovery_policy_is_refused(tmp_path):
    from sevi.common import load_safety, save_safety
    from sevi.filter import SafetyFilter

    def new():
        return SafetyFilter(make(ESC, CFG.esc), make(RecoveryPolicy, CFG.recovery), torch.device("cpu"), tau_risk=0.3)

    save_safety(tmp_path / "safety.pt", new(), recovery=False)
    assert load_safety(tmp_path / "safety.pt", new(), need_recovery=False).tau_risk == 0.3
    with pytest.raises(RuntimeError, match="no recovery policy"):
        load_safety(tmp_path / "safety.pt", new())
    save_safety(tmp_path / "safety.pt", new())
    load_safety(tmp_path / "safety.pt", new())


def test_bc_weight_pulls_the_policy_towards_demonstrations():
    device, distance = torch.device("cpu"), {}
    for weight in (0.0, 2.5):
        torch.manual_seed(0)
        cfg = OmegaConf.merge(CFG.rlpd, {"bc_weight": weight, "batch_size": 16})
        policy = RLPD(cfg, ("wrist", "side"), 2, 2, TinyBackbone(), device)
        n = 16
        obs = {**{c: torch.randint(0, 255, (n, 128, 128, 3), dtype=torch.uint8) for c in ("wrist", "side")}, "state": torch.randn(n, 2)}
        batch = {"obs": obs, "next_obs": obs, "action": torch.full((n, 2), 0.7), "reward": torch.ones(n), "terminal": torch.zeros(n)}
        for _ in range(60):
            policy.update([batch], n_demos=n)
        one = {k: v[0].numpy() for k, v in obs.items()}
        distance[weight] = np.abs(policy.act(one, deterministic=True) - 0.7).mean()
    assert distance[2.5] < 0.15 and distance[2.5] < distance[0.0]


def test_early_warning_ignores_the_violating_step():
    from sevi import filter as f

    def fake_score(esc, ep, device):
        return ep["risk"], None

    original, f.score_episode = f.score_episode, fake_score
    try:
        safe = {"risk": np.full(30, 0.2), "unsafe": np.zeros(30)}
        unsafe = np.zeros(30)
        unsafe[-1] = 1
        warned = {"risk": np.r_[np.full(19, 0.1), np.full(10, 0.9), 0.0], "unsafe": unsafe}
        late = {"risk": np.r_[np.full(29, 0.1), 0.9], "unsafe": unsafe}
        assert f.early_warning(None, [safe, warned], "cpu") == 1.0
        assert f.early_warning(None, [safe, late], "cpu") < 0.5
    finally:
        f.score_episode = original


def test_block_pluck_saved_state_replays_exactly():
    from sevi.envs.block_pluck import BlockPluckEnv

    env = BlockPluckEnv(OmegaConf.create({"max_steps": 300, "seed": 0}))
    env.reset()
    for _ in range(5):
        env.step(np.array([1.0, 0.5, -1.0, 1.0]))
    saved, ends = env.save_state(), []
    for _ in range(2):
        env.load_state(saved)
        for _ in range(10):
            obs, *_ = env.step(np.array([-0.5, 0.2, 0.4, -1.0]))
        ends.append((obs["state"], env.t))
    assert np.asarray(next(env.recover())).shape == (4,)
    env.close()
    np.testing.assert_allclose(ends[0][0], ends[1][0], atol=1e-6)
    assert ends[0][1] == ends[1][1] == 15


def test_recovery_copies_only_the_recovery_part_of_the_batch(trained_esc):
    """The first half says "action +1", the rest "action -1"; only the first half may be copied."""
    esc, episodes = trained_esc
    buffer = buffer_from_episodes(episodes, "cpu")
    policy = make(RecoveryPolicy, OmegaConf.create({"lr": 1e-3, "gamma": 0.95, "tau": 0.005, "bc_weight": 1000.0}))
    batch = buffer.sample(64)
    batch["action"] = torch.cat([torch.ones(32, 2), -torch.ones(32, 2)]).to(batch["action"]) * 0.8
    for _ in range(200):
        policy.update(batch, esc, n_recovery=32)
    assert policy.act(esc.features(batch["obs"]))[:32].mean() > 0.5


def test_split_handles_few_or_no_rollouts():
    from scripts.train_offline import split

    cfg = OmegaConf.create({"collect": {"calibration": 50, "test": 20}})
    assert split([], cfg, max_share=1 / 3) == ([], [], [])
    assert [len(x) for x in split(list(range(2)), cfg, max_share=1 / 3)] == [2, 0, 0]
    assert [len(x) for x in split(list(range(300)), cfg, max_share=1 / 3)] == [230, 50, 20]
    with pytest.raises(ValueError):
        split(list(range(60)), cfg)


def test_consuming_episodes_gives_the_same_buffer():
    episodes = [episode(np.arange(4.0) + i, np.full((3, 2), i, np.float32), False) for i in range(3)]
    a = buffer_from_episodes(list(episodes), "cpu")
    b = buffer_from_episodes(episodes, "cpu", consume=True)
    assert not episodes and len(a) == len(b) == 9
    for k in ("action", "terminal"):
        np.testing.assert_array_equal(a.data[k], b.data[k])
    np.testing.assert_array_equal(a.data["obs"]["state"], b.data["obs"]["state"])


def test_stored_views_match_the_features_of_the_images():
    policy = make(RLPD, CFG.rlpd)
    encoder = policy.critic.encoder
    rng = np.random.default_rng(0)
    image = np.repeat(rng.integers(0, 255, (3, 1, 1, 3), np.uint8), 128, 1).repeat(128, 2)  # One colour: shifts change nothing.
    raw = {"wrist": image, "state": np.zeros((3, 2), np.float32)}
    batch = {k: torch.as_tensor(v) for k, v in encoder.views(raw, 2).items()}
    assert batch["wrist"].shape == (3, 2, *TinyBackbone.out_shape)
    direct = encoder.features({k: torch.as_tensor(v) for k, v in raw.items()})
    torch.testing.assert_close(encoder.features(batch, augment=True)["wrist"], direct["wrist"], atol=1e-3, rtol=1e-3)


def test_explore_split_calibrates_on_successful_episodes(tmp_path):
    from scripts.train_offline import split_explore

    cfg = OmegaConf.create({"data_dir": str(tmp_path), "task": "t", "collect": {"calibration": 2, "test": 1}})
    for i in range(36):
        ep = episode(np.arange(3.0), np.full((2, 2), i, np.float32), unsafe_end=i % 3 == 0)
        if i % 3 == 1:
            ep["terminal"][-1] = 0  # Ran out of time.
        save_episode(tmp_path / "t" / f"explore_s{i % 2}.h5", ep)
    safe, unsafe = split_explore(cfg)
    assert [len(x) for x in safe] == [21, 2, 1] and [len(x) for x in unsafe] == [9, 2, 1]
    assert all(ep["terminal"][-1] == 1 for ep in safe[1] + safe[2])


def test_recorder_keeps_last_steps():
    recorder = EpisodeRecorder({"state": np.zeros(1, np.float32)})
    for i in range(1, 6):
        recorder.add(np.full(1, i, np.float32), {"state": np.full(1, i, np.float32)}, 0.0, i == 5, i == 5)
    episode = recorder.episode(last=2)
    assert episode["action"][:, 0].tolist() == [4, 5]
    assert episode["obs"]["state"][:, 0].tolist() == [3, 4, 5]  # Observation before each action, plus the final one
    assert episode["unsafe"].tolist() == [0, 1]


def test_policies_without_cameras_ignore_the_images(trained_esc):
    """`policy_cameras: false`: only the safety critic sees the images."""
    esc, _ = trained_esc
    a, b = obs(0.3), obs(0.3)
    b["wrist"] = np.full_like(b["wrist"], 200)
    args = ((), 2, 2, TinyBackbone(), torch.device("cpu"))
    policy, recovery = RLPD(CFG.rlpd, *args), RecoveryPolicy(CFG.recovery, *args)
    assert np.allclose(policy.act(a, deterministic=True), policy.act(b, deterministic=True))
    buffer = buffer_from_episodes([episode([0.0, 0.1, 0.2], np.zeros((2, 2), np.float32), True)], "cpu")
    before = recovery.actor.head[0].weight.clone()
    for _ in range(2):
        recovery.update(buffer.sample(8), esc)
    policy.update([buffer.sample(8)])
    assert not torch.equal(before, recovery.actor.head[0].weight)
    action, _ = SafetyFilter(esc, recovery, torch.device("cpu"), tau_risk=0.0).act(a, np.zeros(2, np.float32))
    assert action.shape == (2,) and set(policy.critic.encoder.views({k: v[None] for k, v in a.items()}, 2)) == {"state"}


@pytest.mark.parametrize("force,slip,tilt,broken", [(6.3, 0.0002, 0.01, []), (10.1, 0, 0, ["too_much_force"]), (0, 0.0031, 0, ["part_slipped"]), (0, 0, 0.18, ["part_slipped"])])
def test_assembly_limits(force, slip, tilt, broken):
    from sevi.envs.assembly import broken_rules

    limits = OmegaConf.load(ROOT / "configs" / "peg_insert.yaml").env
    assert [name for name, happened in broken_rules(force, slip, tilt, limits).items() if happened] == broken
