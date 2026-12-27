# Add your own task

A task is one Python class and one config file. Nothing in `sevi/` outside `envs/` needs to change.

## 1. Write the environment

Subclass `sevi.envs.base.Env`. SEVI only calls `reset`, `step` and `close`.

```python
from sevi.envs.base import Env

class MyTask(Env):
    cameras = ("front", "wrist")     # names of the images in obs
    state_dim, action_dim = 16, 4

    def __init__(self, cfg):         # cfg is the `env` section of the config, plus the seed
        self.max_steps = cfg.max_steps

    def reset(self):
        return {"front": rgb, "wrist": rgb, "state": state}   # uint8 (128, 128, 3) and float32

    def step(self, action):          # float32 in [-1, 1]
        ...
        return obs, reward, done, {"success": success, "unsafe": unsafe, "violations": ["dropped"]}
```

`unsafe` is the safety signal. It ends the episode, and it is all the critic learns from, so define it with care:

- **It must be preventable.** If nothing can stop the violation once the robot has started moving, no filter can help. Keep the arm slow enough to stop in time.
- **The action must mean the same thing in every state.** Measure motions from the current hand pose. If the target runs ahead of the hand, a "stop" does not stop the arm.
- **It must be visible** in the images or the state.

## 2. Add a config

`configs/my_task.yaml` holds only what differs from `configs/default.yaml`:

```yaml
env:
  cls: my_package.my_task:MyTask
  max_steps: 200
```

If the state already says everything the task needs, set `policy_cameras: false`. The task and recovery policies then learn from the state alone, which is faster. The safety critic still sees the cameras. The assembly tasks do this.

The scripts now know your task: `bash scripts/collect_data.sh my_task`, and so on. The next sections say what they need.

## 3. Provide data

| Kind | What it shows | How many | Ways to record it |
|---|---|---|---|
| `success` | The task done well | 120 | `expert()` script or teleoperation |
| `failure` | Violations | 170 or more | Scripts or teleoperation, **and** rollouts of a learning policy |
| `recovery` | From just before a violation back to safety | 150 | `recover()` script or teleoperation |

Two optional kinds:

| Kind | What it shows | Needs | Recorded by |
|---|---|---|---|
| `attempt` | Tries of random quality, clean to clumsy, so the critic learns what separates them | `attempt()` | `collect.py`, with `collect.attempt` above 0 |
| `rescue` | What an expert does at an alarm, until the task is done | `rescue(way)`, `RESCUES` | `collect_rescues.py`, after the critic is trained |

**Choose what recovery learns** with `recovery.data`:

- `recovery` (the paper): get back to safety, then the task policy continues. Uses the `recovery` episodes.
- `rescue`: complete the task. Uses the `rescue` episodes. `recovery.hold` says how many steps recovery keeps control after an alarm. Block Plucking keeps it until the episode ends, because the task policy did not know how to go on after a stop. Peg insertion hands back after one step, as in the paper.

If your simulator can go back in time, add `save_state()` and `load_state()`. The expert can then try several ways out from the same alarm.

Set `online.takeover_penalty: 1.0` if the task policy starts to rely on recovery (`recovery active` keeps rising during training). It then loses reward whenever recovery has to step in.

For scripts, implement `expert`, `near_failure`, `fail` and `recover` as generators of actions. `sevi/envs/assembly.py` has examples. For teleoperation, run `collect.py --teleop keyboard` (or `spacemouse`).

**The demonstrations must include the situations the policy will get into.** An expert with exact knowledge may never get there. Our first gear expert always hit the shaft, so the policies got stuck on its rim. Now it lines up with the same error as the policy and has to find the way in from the rim. Also avoid motions on a timer: a policy has no clock.

**Do not rely on scripted failures alone.** In our tests a critic trained that way was perfect on held-out scripts and missed most failures of a learning policy. In simulation, record those failures with `train_online.py --explore`.

## 4. Check before training online

`train_offline.py` writes `runs/<task>/safety.json`. Look at:

- `caught_in_time_test`: share of violations announced early enough, at the threshold that disturbs half of the safe episodes. If it is low, collect more failures, from several different policies.
- `early_warning_test`: how well risk rises before a violation. 0.5 is guessing, 1.0 is perfect. Below about 0.9, collect more failures. This does not apply where accidents are sudden (`esc.lead: 0`), as in the assembly tasks: there, risk only rises with the harmful action itself.
- `test_explore`: the share of violations caught (`tpr`) and of safe episodes left alone (`tnr`) on held-out rollouts.

Good scores here are necessary, not sufficient. They do not test the recovery policy, so watch `unsafe events` in the first few thousand online steps.
