"""Small matched PPO experiment with a spline KAN and an MLP actor."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from .building import Building, DAY, DIGEST, STEP
from .pilot import new_experiment, totals, write_csv

PROTOCOL = dict(
    model_sha256=DIGEST, train_days=[8, 34, 48, 62, 76, 90, 104, 300, 320, 344],
    validation_days=[40, 310], test_days=[22, 114, 332], steps=192, warmup_days=1,
    seeds=[11, 23, 47], episodes=32, rollout_episodes=2, lr=0.003,
    epochs=5, batch_size=96, gamma=0.99, gae_lambda=0.95, clip_ratio=0.2,
    comfort_weight=5.0, variation_weight=0.03, critic_weight=0.5,
    energy_margin_fraction=0.05, discomfort_margin_kh_per_day=0.5,
    formula_action_rmse_limit=0.025, formula_max_action_error=0.1,
    selection="minimum validation penalty, evaluated every 8 episodes",
)


class SplineActor(nn.Module):
    """Single-output KAN layer with four learnable linear splines on fixed knots."""
    def __init__(self):
        super().__init__()
        self.values = nn.Parameter(torch.zeros(4, 5))
        self.bias = nn.Parameter(torch.tensor(-0.45))

    def forward(self, x):
        position = (x.clamp(-1, 1) + 1) * 2
        left = position.long().clamp(max=3)
        feature = torch.arange(4, device=x.device)
        start = self.values[feature, left]
        end = self.values[feature, left + 1]
        return self.bias + (start + (position-left) * (end-start)).sum(dim=-1)


class Policy(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind == "KAN":
            self.actor = SplineActor()
        else:
            self.actor = nn.Sequential(nn.Linear(4, 4), nn.Tanh(), nn.Linear(4, 1), nn.Flatten(0, 1))
            nn.init.zeros_(self.actor[2].weight)
            nn.init.constant_(self.actor[2].bias, -0.45)
        self.critic = nn.Sequential(nn.Linear(4, 32), nn.Tanh(), nn.Linear(32, 1))
        self.log_std = nn.Parameter(torch.tensor(-0.65))

    def command(self, x):
        with torch.no_grad():
            return float((1 + self.actor(torch.from_numpy(x)[None]).tanh().item()) / 2)


def penalty(row):
    return row["energy_kwh"] + PROTOCOL["comfort_weight"] * row["discomfort_kh"] + PROTOCOL["variation_weight"] * row["variation"]


def evaluate(building, day, command):
    building.reset(day)
    states, rows = [], []
    for _ in range(PROTOCOL["steps"]):
        state = building.state()
        states.append(state)
        rows.append(building.step(None if command is None else command(state)))
    return np.array(states), totals(rows)


def rollout(building, policy, day):
    building.reset(day)
    states, samples, logps, rewards, values = [], [], [], [], []
    with torch.no_grad():
        for _ in range(PROTOCOL["steps"]):
            state = torch.from_numpy(building.state())[None]
            dist = Normal(policy.actor(state), policy.log_std.exp())
            latent = dist.sample()
            action = (latent.tanh().item() + 1) / 2
            states.append(state[0])
            samples.append(latent.item())
            logps.append(dist.log_prob(latent).item())
            values.append(policy.critic(state).item())
            rewards.append(-penalty(building.step(action)))
        # Bootstrap time-limited episodes at the final physical state.
        values.append(policy.critic(torch.from_numpy(building.state())[None]).item())
    advantages = np.empty(len(rewards), dtype=np.float32)
    carry = 0.0
    for i in reversed(range(len(rewards))):
        delta = rewards[i] + PROTOCOL["gamma"] * values[i+1] - values[i]
        carry = delta + PROTOCOL["gamma"] * PROTOCOL["gae_lambda"] * carry
        advantages[i] = carry
    returns = advantages + np.array(values[:-1], dtype=np.float32)
    return (torch.stack(states), torch.tensor(samples), torch.tensor(logps),
            torch.from_numpy(advantages), torch.from_numpy(returns))


def ppo_loss(policy, x, latent, old_logp, advantage, returns):
    dist = Normal(policy.actor(x), policy.log_std.exp())
    ratio = (dist.log_prob(latent) - old_logp).exp()
    bound = PROTOCOL["clip_ratio"]
    objective = torch.minimum(ratio*advantage, ratio.clamp(1-bound, 1+bound)*advantage)
    error = policy.critic(x).squeeze(-1) - returns
    return -objective.mean() + PROTOCOL["critic_weight"] * error.square().mean()


def update(policy, optimizer, batch):
    x, latent, old_logp, advantage, returns = [torch.cat(parts) for parts in zip(*batch)]
    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)
    if isinstance(optimizer, torch.optim.LBFGS):
        # Curvature pairs belong to this rollout's objective only.
        optimizer.state.clear()
        def closure():
            optimizer.zero_grad()
            loss = ppo_loss(policy, x, latent, old_logp, advantage, returns)
            loss.backward()
            return loss
        optimizer.step(closure)
        return
    for _ in range(PROTOCOL["epochs"]):
        for idx in torch.randperm(len(x)).split(PROTOCOL["batch_size"]):
            loss = ppo_loss(policy, x[idx], latent[idx], old_logp[idx], advantage[idx], returns[idx])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()


def training_checks(building, kind, seed, episodes, initial_actor=None, resume=None, validation_every=8,
                    actor_factory=None, optimizer_factory=None):
    """Yield the policy after each validation, at a completed PPO batch boundary."""
    if validation_every % PROTOCOL["rollout_episodes"]:
        raise ValueError("Validate after complete PPO batches")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    policy = Policy(kind)
    if actor_factory is not None:
        with torch.random.fork_rng(devices=[]):
            policy.actor = actor_factory()
    if initial_actor is not None:
        policy.actor.load_state_dict(initial_actor)
    optimizer = (torch.optim.Adam(policy.parameters(), lr=PROTOCOL["lr"]) if optimizer_factory is None
                 else optimizer_factory(policy))
    start = 0
    if resume is not None:
        policy.load_state_dict(resume["policy"])
        optimizer.load_state_dict(resume["optimizer"])
        rng.bit_generator.state = resume["weather_rng"]
        torch.set_rng_state(resume["torch_rng"])
        start = resume["episode"]
    batch = []
    for episode in range(start+1, episodes+1):
        day = int(rng.choice(PROTOCOL["train_days"]))
        batch.append(rollout(building, policy, day))
        if len(batch) == PROTOCOL["rollout_episodes"]:
            update(policy, optimizer, batch)
            batch.clear()
        if episode % validation_every == 0:
            metrics = [evaluate(building, day, policy.command)[1] for day in PROTOCOL["validation_days"]]
            score = float(np.mean([penalty(m) for m in metrics]))
            yield dict(episode=episode, validation_penalty=score), policy, optimizer, rng


def train(building, folder, kind, seed, initial_actor=None):
    checkpoint = folder / "checkpoints" / f"{kind}-{seed}.pt"
    history = []
    best = float("inf")
    for row, policy, _, _ in training_checks(building, kind, seed, PROTOCOL["episodes"], initial_actor):
        history.append(row)
        if row["validation_penalty"] < best:
            best = row["validation_penalty"]
            torch.save(policy.state_dict(), checkpoint)
    write_csv(folder / f"validation-{kind}-{seed}.csv", history)
    print(kind, seed, "best validation penalty", round(best, 2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--seed", type=int, choices=PROTOCOL["seeds"])
    args = parser.parse_args()
    if args.folder is None:
        folder = new_experiment()
        (folder / "checkpoints").mkdir()
        (folder / "config.json").write_text(json.dumps(PROTOCOL, indent=2))
        print(folder)
        return
    if args.seed is None or json.loads((args.folder / "config.json").read_text()) != PROTOCOL:
        parser.error("Select a seed and an experiment created with the current protocol")
    (args.folder / "checkpoints").mkdir(exist_ok=True)
    torch.set_num_threads(1)
    building = Building()
    try:
        for kind in ("MLP", "KAN"):
            train(building, args.folder, kind, args.seed)
    finally:
        building.close()


if __name__ == "__main__":
    main()
