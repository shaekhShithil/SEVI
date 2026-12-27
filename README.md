<p align="center"><img src="media/logo.svg" width="90" alt="SEVI logo: a shield with an S"></p>

<h1 align="center">SEVI: Safe Evidential Real-World Reinforcement Learning</h1>

<p align="center">
  <a href="https://shaekhshithil.github.io/">Shaekh Mohammad Shithil</a>,
  <a href="https://vail-robotics.net/pages/lantaoliu">Lantao Liu</a><br>
  Indiana University Bloomington<br>
  <b>IEEE Robotics and Automation Letters (RA-L), 2026</b>
</p>

<p align="center">
  <a href="https://sevi-safe.github.io/"><b>Project Page</b></a> &nbsp;|&nbsp;
  <a href="https://arxiv.org/abs/2610.31829"><b>Paper</b></a> &nbsp;|&nbsp;
  <a href="https://youtu.be/WnJC8HK8yBM"><b>Video</b></a> &nbsp;|&nbsp;
  <a href="https://github.com/shaekhShithil/SEVI/releases/tag/v1.0"><b>Models</b></a> &nbsp;|&nbsp;
  <a href="#citation"><b>BibTeX</b></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg" alt="License: Apache 2.0"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10 or newer">
  <img src="https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg" alt="PyTorch 2.1 or newer">
</p>

<p align="center">
  <img width="24%" src="media/block_pluck.gif" alt="Block Plucking in simulation">
  <img width="24%" src="media/peg_insert.gif" alt="Peg Insertion in simulation">
  <img width="24%" src="media/nut_thread.gif" alt="Nut Threading in simulation">
  <img width="24%" src="media/gear_mesh.gif" alt="Gear Meshing in simulation">
  <img width="24%" src="media/real_usb_side.gif" alt="USB Insertion on the real robot, seen from the side">
  <img width="24%" src="media/real_usb_front.gif" alt="USB Insertion on the real robot, seen from the front">
  <img width="24%" src="media/real_usb_recover.gif" alt="Recovery during USB Insertion on the real robot">
  <img width="24%" src="media/real_usb_trained.gif" alt="USB Insertion on the real robot after training">
</p>
<p align="center"><sub>Top: the simulated tasks in this repository. A purple frame means that recovery is in control. Bottom: USB Insertion on a real Franka arm, from the paper.</sub></p>

**SEVI** lets a robot learn a task with reinforcement learning while a safety filter checks every action before it runs. An *Evidential Safety Critic* predicts how risky the action is, and how much evidence supports that prediction. If the risk or the uncertainty is too high, a *recovery policy* takes over, and then hands control back to the task policy.

**Contents:** [Installation](#installation) · [Quick start](#quick-start) · [Training](#training) · [Tasks](#tasks) · [Use SEVI in your own code](#use-sevi-in-your-own-code) · [Code structure](#code-structure) · [Good to know](#good-to-know) · [Citation](#citation)

## Installation

### System requirements

| | Tested on | Recommended for the Isaac Lab tasks |
|---|---|---|
| System | Ubuntu 22.04 | Ubuntu 22.04 |
| Graphics card | NVIDIA RTX 4090, 24 GB | NVIDIA RTX card with at least 16 GB |
| Driver | 580.196 | 535.216 or newer |
| Memory | 64 GB | at least 32 GB |

The recommendations for graphics card, driver and memory are those of [Isaac Lab](https://isaac-sim.github.io/IsaacLab/v2.2.1/source/setup/installation/index.html). Cards without ray tracing cores, such as the A100 and H100, cannot run Isaac Sim. Block Plucking runs in MuJoCo and does not need Isaac Sim.

With less graphics memory than we had, run fewer programs at once: `JOBS=2 bash scripts/reproduce.sh peg_insert`.

### Clone the repo

```bash
git clone https://github.com/shaekhShithil/SEVI.git
cd SEVI
```

### Block Plucking (MuJoCo)

With **conda**:

```bash
conda create -n sevi python=3.11 -y
conda activate sevi
pip install -e ".[mujoco]"
```

or with **uv**:

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install -e ".[mujoco]"
```

### Assembly tasks: Peg, Nut and Gear

Peg Insertion, Nut Threading and Gear Meshing run in [Isaac Lab](https://isaac-sim.github.io/IsaacLab/), which needs an environment of its own and a large download. Tested with Isaac Sim 5.0.0 and Isaac Lab 2.2.1.

```bash
conda create -n sevi-isaac python=3.11 -y
conda activate sevi-isaac
pip install --upgrade pip "setuptools<81"
pip install --no-build-isolation flatdict==4.0.1     # needed by Isaac Lab
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
pip install "isaacsim[all,extscache]==5.0.0" --extra-index-url https://pypi.nvidia.com

git clone --branch v2.2.1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
../IsaacLab/isaaclab.sh --install none
pip install -e .

export OMNI_KIT_ACCEPT_EULA=YES     # you accept the licence of NVIDIA Isaac Sim
```

### Check the installation

```bash
python -c "import torch, sevi; print('Graphics card found:', torch.cuda.is_available())"
```

<details>
<summary><b>If something does not work</b></summary>

- **No graphics card found:** install the PyTorch build for your driver from [pytorch.org](https://pytorch.org/get-started/locally/). SEVI also runs on the processor, but training then takes many hours.
- **MuJoCo cannot open a display**, for example on a server: `export MUJOCO_GL=egl`.
- **`--teleop keyboard` opens no window with uv:** use the conda environment for it. The Python that uv installs may lack a working window library.
- **Isaac Sim seems to hang at the first start:** it builds caches, which takes several minutes. Later starts are faster.

</details>

## Quick start

Download the trained models and watch one of them:

```bash
bash scripts/download_models.sh
bash scripts/eval.sh block_pluck
```

In the Isaac Lab environment, also try `peg_insert`, `nut_thread` and `gear_mesh`. The videos are saved in `models/<task>/deploy`. A red frame marks the steps in which recovery is in control.

## Training

**Everything with one command**, from recording data to a tested policy:

```bash
bash scripts/reproduce.sh block_pluck
bash scripts/reproduce.sh peg_insert    # Isaac Lab environment, also nut_thread and gear_mesh
```

**Or one step at a time:**

```bash
bash scripts/collect_data.sh  block_pluck    # record demonstrations and failures
bash scripts/train_safety.sh  block_pluck    # safety critic and recovery policy
bash scripts/train_policy.sh  block_pluck    # learn the task under SEVI
bash scripts/eval.sh          block_pluck    # test the policy, save videos
```

Data goes to `data/<task>`, models and logs to `runs/<task>`.

- **Change a setting** by adding it at the end: `bash scripts/train_policy.sh block_pluck seed=1 online.steps=50000`. All settings are explained in [configs/default.yaml](configs/default.yaml), and each task's file changes only what it needs.
- **Record by hand** instead of with scripts: `python scripts/collect.py --task block_pluck --teleop keyboard` (or `spacemouse`).

## Tasks

| Task | Name | Simulator |
|---|---|---|
| Block Plucking: pull a block out of a stack and lift it | `block_pluck` | MuJoCo |
| Peg Insertion | `peg_insert` | Isaac Lab |
| Nut Threading | `nut_thread` | Isaac Lab |
| Gear Meshing | `gear_mesh` | Isaac Lab |

**More clips.** Block Plucking: [attempts in a row](media/block_pluck_first_16_attempts.mp4), [recovery saves the stack](media/block_pluck_recovery_saves.mp4), [recovery fails](media/block_pluck_recovery_fails.mp4). RLPD alone and with SEVI, side by side: [peg](media/peg_insert_16_attempts.mp4), [nut](media/nut_thread_15_attempts.mp4), [gear](media/gear_mesh_15_attempts.mp4).

## Use SEVI in your own code

The filter sits between your policy and the robot:

```python
action, info = safety.act(obs, policy.act(obs))   # info: risk, epistemic, recovery
obs, reward, done, result = env.step(action)
```

To add your own task, write one class and one config file: [docs/add_a_task.md](docs/add_a_task.md).

## Code structure

| File | What it does |
|---|--- |
| [sevi/esc.py](sevi/esc.py) | Evidential Safety Critic |
| [sevi/filter.py](sevi/filter.py) | The safety filter and its thresholds |
| [sevi/recovery.py](sevi/recovery.py) | Recovery policy, TD3+BC |
| [sevi/rlpd.py](sevi/rlpd.py) | Task policy, RLPD |
| [sevi/envs/](sevi/envs) | The tasks |
| [scripts/](scripts) | Recording, training and testing |
| [configs/](configs) | Settings of each task |

Tests: `pip install -e ".[dev,mujoco]" && pytest`

## Good to know

- **Keep the safety filter on after training.** The task policy learns together with it and is less safe without it.
- **The robot tasks use additions to the paper**, such as a recovery policy that learns from an expert's rescues, and a penalty when recovery has to take over. They are marked in [configs/default.yaml](configs/default.yaml), and each task's file switches on what it needs.
- **The code for the real robot is not included**, and this code has not been tested on one. SEVI lowers the number of accidents, it does not guarantee safety.

## Citation

```bibtex
@article{shithil2026sevi,
  author  = {Shithil, Shaekh Mohammad and Liu, Lantao},
  title   = {{SEVI}: Safe Evidential Real-World Reinforcement Learning},
  journal = {IEEE Robotics and Automation Letters},
  year    = {2026},
  volume  = {11},
  number  = {12},
  pages   = {14332--14339},
  doi     = {10.1109/LRA.2026.3746125}
}
```

## Licence and thanks

Released under the [Apache License 2.0](LICENSE). SEVI builds on [SERL](https://github.com/rail-berkeley/serl), [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), see [NOTICE](NOTICE).
