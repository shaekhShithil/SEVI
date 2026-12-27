# SEVI: Safe Evidential Real-World Reinforcement Learning

A small PyTorch implementation of SEVI. A robot learns a task with reinforcement learning while a **safety filter** watches every action. Before an action is executed, the *Evidential Safety Critic* predicts how likely it leads to an accident, and how uncertain that prediction is. If either is too high, a *recovery policy* takes over.

![Block Plucking](media/block_pluck_scene.png)

## Tasks

| Task | Name | Simulator |
|---|---|---|
| Block Plucking: pull a block out of a stack and lift it | `block_pluck` | MuJoCo |
| Peg insertion | `peg_insert` | Isaac Lab |
| Nut threading | `nut_thread` | Isaac Lab |
| Gear meshing | `gear_mesh` | Isaac Lab |
| Toy example in 2D | `toy` | none |

Clips of Block Plucking: [attempts in a row](media/block_pluck_first_16_attempts.mp4), [recovery saves the stack](media/block_pluck_recovery_saves.mp4), [recovery fails](media/block_pluck_recovery_fails.mp4).
RLPD alone and with SEVI, side by side: [peg](media/peg_insert_16_attempts.mp4), [nut](media/nut_thread_15_attempts.mp4), [gear](media/gear_mesh_15_attempts.mp4).

## Good to know

- **Keep the safety filter on after training.** The task policy learns together with it and is less safe without it.
- **The robot tasks use additions to the paper**, such as a recovery policy that learns from an expert's rescues, and a penalty when recovery has to take over. They are marked in `configs/default.yaml`, and each task's file switches on what it needs.
- **Nothing here has been tested on a real robot.** SEVI lowers the number of accidents, it does not guarantee safety.

## Install

```bash
pip install -e ".[mujoco]"      # Python 3.10+. Training needs an NVIDIA graphics card, without one it takes many hours
```

This is enough for Block Plucking and the toy example. The first run downloads the ResNet-10 weights released with SERL.

The assembly tasks also need [Isaac Lab](https://isaac-sim.github.io/IsaacLab/). Install it first, then run the command above in the same environment.

## Quick start

**One command per task**, from recording data to a tested policy:

```bash
bash scripts/reproduce.sh toy                # 2D, no simulator
bash scripts/reproduce.sh block_pluck
bash scripts/reproduce.sh peg_insert         # Isaac Lab, also nut_thread and gear_mesh
```

**Or step by step:**

```bash
T="--task block_pluck"
python scripts/collect.py          $T                    # 1. demonstrations, failures, recoveries
python scripts/train_online.py     $T --explore seed=1   # 2. how a learning policy fails. Repeat with other seeds
python scripts/train_offline.py    $T                    # 3. safety critic and alarm thresholds
python scripts/collect_rescues.py  $T seed=1             # 4. what an expert does at an alarm. Repeat with the same seeds
python scripts/train_offline.py    $T --recovery         # 5. recovery policy, learned from the rescues
python scripts/train_online.py     $T                    # 6. learn the task under the safety filter
python scripts/deploy.py           $T                    # 7. run it, save videos and statistics
```

The toy example uses the paper's own recovery and needs no steps 4 and 5.

**With trained models** in `models/<task>` (`safety.pt` and `policy.pt`):

```bash
python scripts/deploy.py --task peg_insert --run models/peg_insert
```

Settings are in `configs/default.yaml`, and each task's file changes only what it needs. Change one on the command line with `key=value`, for example `online.steps=5000 seed=1`. To record by hand instead of with scripts, add `--teleop keyboard` or `--teleop spacemouse` to `collect.py`.

## The method at run time

```python
action, info = safety.act(obs, policy.act(obs))   # info: risk, epistemic, recovery
obs, reward, done, result = env.step(action)
```

## Code

| File | What it does | Paper |
|---|---|---|
| `sevi/esc.py` | Evidential Safety Critic | Eq. 5–17 |
| `sevi/filter.py` | The safety filter and its thresholds | Eq. 18–19 |
| `sevi/recovery.py` | Recovery policy, TD3+BC | Eq. 20 |
| `sevi/rlpd.py` | Task policy, RLPD | Section IV-C |
| `sevi/envs/` | The tasks | |

- [Add your own task](docs/add_a_task.md)
- Tests: `pip install -e ".[dev,mujoco]" && pytest`

## Licence

Apache-2.0. Parts come from other projects, see [NOTICE](NOTICE).
