# Hollow Knight RL — an agent that beats Hornet

A reinforcement-learning agent that learned to fight **Hornet Protector** (Hall of Gods, Attuned) in *Hollow Knight*.
A small C# mod turns the game into a step-by-step environment; a PPO agent in PyTorch plays it.

![Two-mask flawless win](docs/media/flawless-2-masks.gif)

*A flawless win with only 2 masks of health (8 s clip, real game, real time).*

## Results

**Final test — 100 fights at full health (5 masks), greedy policy, no learning during the test:**

| | |
|---|---|
| Wins | **99 / 100** |
| Flawless wins (no hit taken) | **42** |
| Median time to kill | **22.9 s** |
| Fastest kill | **14.1 s** |

![100-fight test](docs/media/test-100-fights.png)

**Harder stage — 2 masks (two hits and the fight is lost):** about **83 % wins** over the last 1,000 training fights,
fastest win **12.8 s**. Kill time dropped from ~28 s to ~22 s while health was cut from 3 to 2 masks.

![3 masks then 2 masks](docs/media/two-mask-results.png)

## How it works

- **Lockstep mod (`mod/HkGym`).** A Modding-API mod runs a small JSON-over-TCP server inside the game. Between agent
  steps the game is frozen; each step advances a fixed number of 1/60 s frames (frame-skip 4 → 15 decisions per
  second). Training therefore runs as fast as the PC can render, not at the speed of the game clock.
  The mod also sets the loadout (masks, nail, charms), resets the boss scene and reports wins, losses and kill time.
  Protocol: [`docs/PROTOCOL.md`](docs/PROTOCOL.md), [`docs/PROTOCOL_v1_vision.md`](docs/PROTOCOL_v1_vision.md).
- **Observation** ([`hkgym/obs_v1.py`](hkgym/obs_v1.py), design notes in [`docs/v1_inputs.md`](docs/v1_inputs.md)):
  - **86 numbers** from the game state: Knight and Hornet position/velocity/state, the nearest hazards, arena
    distances, health, timers (+ fight time).
  - **A 17-channel 86×86 image**: four grayscale frames at 0 / 0.07 / 0.2 / 0.6 s ago (motion history), plus
    masks and velocity maps for the Knight, the nail slash, Hornet, her needle and her thread spheres.
  - **A 2×32×32 crop around Hornet** so the network can read her pose (wind-ups) at higher resolution.
- **Actions:** MultiDiscrete `(3, 3, 2, 2, 2)` — move left/none/right, aim down/none/up, jump, attack, dash.
- **Learning:** PPO ([`train.py`](train.py), network in [`hkrl/model.py`](hkrl/model.py): CNN for the image + MLP for
  the numbers → shared features → one head per action dimension + value).
- **Reward** ([`hkrl/reward.py`](hkrl/reward.py)): a **chain reward** — every hit on Hornet pays a base amount, and hits
  that follow each other quickly pay more — plus, in the later stages, a **kill-time bonus** on a win (faster kill,
  bigger bonus; nothing on a loss). No hand-made penalties for "bad" moves.
- **Curriculum** ([`configs/README.md`](configs/README.md)): 5 masks → a "dojo" stage where the mod keeps both fighters
  alive for long practice fights → real fights with 3 masks → 2 masks. Each stage warm-starts from the previous one.
- **Two game copies** ([`vecctl.py`](vecctl.py)): later stages run two Hollow Knight instances side by side (second one
  on its own port, small window) and batch both into one policy forward — roughly double the experience per hour.

## Repository layout

```
mod/HkGym/       C# mod source (HkGym.cs + project file; build against your own game install)
hkgym/           TCP client, observation builder, paths (hkgym/paths.py = the only machine-specific settings)
hkrl/            environment wrapper, model, reward, exploit detector, self-imitation buffer, recording helpers
train.py         PPO trainer (single or two-instance)
vecctl.py        second game instance (copy, install mod, launch, stop)
modctl.py        install / remove the mod, stop the game
launch_game.py   back up saves, start the game, wait for the mod
build_mod.py     build the mod with dotnet
examples/run_stage.py   example launcher for one curriculum stage
configs/         the stage configs that were really trained + fake-backend test configs
tests/           fake game backend + unit tests (run on Linux/macOS/Windows without the game)
docs/            protocol and observation design, media
```

## Running it

Requirements: **Windows**, a **legal copy of Hollow Knight** (1.5.x, Steam), the
[Hollow Knight Modding API](https://github.com/hk-modding/api) installed, the .NET SDK (to build the mod),
Python 3.11+ and `pip install -r requirements.txt`. An NVIDIA GPU helps (this was trained on an RTX 3050 laptop GPU).

```bat
:: 1. tell the code where things are (defaults: the usual Steam folder, and ~/hkrl as working folder)
set HK_GAME_DIR=D:\Games\Hollow Knight
set HKRL_HOME=D:\hkrl
:: 2. train stage 1 (builds the mod, starts the game, installs the mod only while training)
python examples/run_stage.py configs/stage1e_ratio.yaml
:: 3. next stages warm-start from the previous one, see configs/README.md
```

The tests need neither Windows nor the game:

```bash
python -m pytest tests
```

No trained weights are included.

## Honest notes

- **Not pixels only.** The agent sees screen images *and* exact game-state numbers read by the mod (positions,
  velocities, health, hazards). It is not a pure "learn from the screen" agent.
- **Built with AI coding tools.** Most of the code was written together with AI coding assistants, directed and tested
  by me. Comments in the code and configs are partly lab notes from that process.
- **One boss, one build.** Everything was trained and tested on Hornet Protector (Attuned) with a fixed charm build.
- Windows + a legal copy of Hollow Knight + the Modding API are required to train or play; the repository contains no
  game files.

## License

Code: MIT (see [LICENSE](LICENSE)). *Hollow Knight* is © Team Cherry; no game files, assets or binaries are included.
