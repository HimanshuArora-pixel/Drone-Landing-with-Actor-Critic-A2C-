# 🚁 Drone Landing with Actor-Critic (A2C)

Training a drone to land safely on a platform using a from-scratch **Advantage Actor-Critic (A2C)** implementation in PyTorch, on top of a 2D physics-based drone landing game.

The hard part of this project wasn't the network — it was getting the **reward function** right. A naive reward system barely got the agent past a negative average score. After several rounds of debugging reward-hacking exploits (hovering forever, dive-bombing the platform, penalizing the exact behavior needed to land), the final agent lands consistently with an average evaluation score of **~198–200**.

---

## 📦 Project Structure

```
.
├── game/                    # Physics/game engine — originally from Vedant Jumle's repo, MIT licensed
│   ├── config.py
│   ├── drone.py
│   ├── game_engine.py
│   ├── physics.py
│   ├── platform.py
│   └── socket_server.py     # + related socket files
├── drone_env.py              # Gymnasium wrapper around the game engine (custom reward shaping)
├── main.ipynb                 # A2C implementation, training loop, and evaluation
├── best_drone_actor.pth       # Pretrained actor weights
├── best_drone_critic.pth      # Pretrained critic weights
└── README.md
```

---

## 🧠 Credits

- **`game/` (physics engine, rendering, drone dynamics)** — originally built by **Vedant Jumle** as part of his [reinforcement-learning-101](https://github.com/vedant-jumle/reinforcement-learning-101/tree/main/delivery_drone) repo, released under the MIT license. Included here as-is (unmodified) with attribution — go check out his original repo and write-up.
- **`drone_env.py` (Gymnasium wrapper)** — a custom `gym.Env` wrapper around the game engine, Based on the underlying engine's state output, exposing a clean observation/action space and implementing the reward shaping described below.
- **`main.ipynb` (A2C agent, training loop, network architecture, hyperparameters)** — Built from scratch.

---

## 🎮 Environment Details

**Observation space:** `Box(15,)`

| Group | Fields |
|---|---|
| Drone | `x, y`, `vx, vy`, `angle, angular_vel`, `fuel` |
| Platform | `x, y` |
| Relative | `distance_to_platform`, `dx_to_platform`, `dy_to_platform`, `speed` |
| Status | `landed` (0/1), `crashed` (0/1) |

**Action space:** `MultiBinary(3)`

| Index | Action |
|---|---|
| 0 | Main (bottom) thrust |
| 1 | Left thrust |
| 2 | Right thrust |

---

## 🏆 Reward Design

This was the whole project, honestly. Here's the final reward function used in `drone_env.py`:

```python
reward = -0.1  # Every Frame the agent is alive gets small penalty for urgency

if not done:
    reward += distance_delta * 15.0        # closer = good, farther = bad

    if is_close and is_slow:               # is_close: dist < 0.2 | is_slow: speed < 0.2
        reward += 0.1                      #  Exactly cancels the -0.1 (Every frame alive penalty)
                                            # free, but NOT profitable (no farming exploit)

    if current_distance < best_distance - 0.005:
        best_distance = current_distance
        no_progress_steps = 0
    else:
        no_progress_steps += 1

    if no_progress_steps > 150:            # if 5 seconds of hovering around the platform then game over plus penalty for 
        done = True
        reward -= 45.0                     # Penalty of -45 (not more than crashing or it will learn crashing directly is better)

if landed:
    reward += 200.0
elif crashed:
    reward -= 85.0 if fuel <= 0.0 else 75.0    #If fuel empties that means it was hovering around the platform or trying to exploit the reward of getting clode to platform so penalty more than crashing
```

### The debugging journey

Every one of these was found the hard way, by watching the agent converge to a dumb-but-locally-optimal policy and then working out *why*:

1. **Speed-gated distance reward.** An early fix punished any speed below a threshold to stop "hover-farming." Problem: safe landing *requires* slowing down near the pad, so the agent was being taxed exactly when it needed to decelerate — making "crash immediately" cheaper than "attempt a landing."
2. **The no-progress timeout never fired.** The counter was incremented *after* the check that used it, so the `done = True` branch would trigger with the timeout penalty still checking the old, un-incremented value. The episode just silently ended with no penalty ever applied.
3. **Unconditional proximity reward = free money.** The underlying game engine also shaped reward purely on current distance, regardless of trajectory. Combined with the wrapper's own shaping, the agent could sit still near the platform and passively farm reward with zero risk. Fixed by making the wrapper the single source of truth for reward (ignoring the engine's `base_reward` entirely) and shaping only on *change* in distance, not raw proximity.
4. **The "safe haven" hover exploit.** After fixing the above, a new exploit appeared: rewarding "close + slow" outright made hovering near the platform more profitable than actually landing (steady positive reward per frame, farmable almost indefinitely). Fixed by setting that bonus equal in magnitude to the living penalty — hovering nets exactly `0` per frame, so it stops being punished *and* stops being profitable. The agent has nothing to gain by staying, but nothing to lose while lining up either.
5. **Actor/Critic learning rate imbalance.** Sharing one learning rate meant the Critic's value estimates were still noisy early on, so the Actor was chasing an unreliable signal. Giving the Critic a faster learning rate than the Actor stabilized training.
6. **Timeout window tuning.** 60 steps (~2s) was too aggressive and forced kamikaze dives; the final version settled on 150 steps (~5s) — enough time for a careful final approach without allowing indefinite stalling.

---

## 🕸️ Model Architecture

Separate Actor and Critic networks (no shared trunk):

```
Actor:  15 → 128 → 128 → 64 → 3   (LayerNorm + ReLU each hidden layer, Sigmoid output)
Critic: 15 → 128 → 128 → 64 → 1   (LayerNorm + ReLU each hidden layer, linear output)
```

- Actions are sampled independently per thruster from a `Bernoulli` distribution parameterized by the Actor's sigmoid outputs.
- Trained with single-step TD(0) advantage: `td_error = (reward + γ·V(s') ) - V(s)`.
- Actor loss includes an entropy bonus (`-0.01 * entropy`) to encourage exploration.
- Gradients clipped to a max norm of `1.0` for both networks.
- Training runs across **6 parallel environments** (`gym.vector.SyncVectorEnv`), which auto-reset individual sub-envs on episode end.

### Hyperparameters

| Param | Value |
|---|---|
| Episodes | 600 |
| Max steps / episode | 600 |
| Parallel envs | 6 |
| γ (gamma) | 0.99 |
| Actor LR | 0.0003 |
| Critic LR | 0.0006 |
| Entropy coefficient | 0.01 |
| Grad clip norm | 1.0 |

---

## 📈 Results

Training log (average score, last 25 episodes):

| Episode | Avg Score |
|---|---|
| 50 | 149.83 |
| 100 | 146.07 |
| 150 | 198.73 |
| 200 | 73.24 |
| 250 | 199.08 |
| 300 | 188.40 |
| 350 | 189.31 |
| 400 | 197.78 |
| 450 | 139.90 |
| 500 | 188.24 |
| 550 | 198.80 |
| 600 | 198.88 |

The dip around episode 200 is the Actor briefly exploring a "safe hover" policy instead of committing to landing — it recovers because the Critic had already learned the true (high) value of being near the platform, which produces a large TD error whenever the Actor settles for hovering instead of landing.

**Evaluation (5 episodes, deterministic policy):**

| Episode | Score |
|---|---|
| 1 | 198.35 |
| 2 | 196.49 |
| 3 | 197.90 |
| 4 | 201.52 |
| 5 | 199.22 |
| **Average** | **198.70** |

---

## 🚀 Getting Started

1. Clone this repo — everything you need (`game/`, `drone_env.py`, `main.ipynb`) is included.
2. Install dependencies:
   ```bash
   pip install gymnasium numpy torch pygame
   ```
3. **To just watch the trained agent fly:** open `main.ipynb`, skip to the evaluation cells (they load `best_drone_actor.pth`) and run those — no training required.
4. **To train from scratch:** open `main.ipynb` and run all cells top to bottom. Device (CUDA/CPU) is auto-detected. Trained weights will overwrite `best_drone_actor.pth` / `best_drone_critic.pth`.

---

## 🔭 Possible Next Steps

- Move to **PPO** for smoother, more stable policy updates (less jittery flight).
- Add **advantage normalization** across the batch to reduce the reward-scale imbalance between terminal and shaping rewards.
- Increase `max_steps` / retune `gamma` together, since a longer horizon needs a longer effective planning horizon (`1 / (1 - gamma)`) to keep terminal rewards "visible."

---

## 📄 License

MIT — same as the original `game/` engine it's built on. See [Vedant Jumle's repo](https://github.com/vedant-jumle/reinforcement-learning-101) for the original license terms.
