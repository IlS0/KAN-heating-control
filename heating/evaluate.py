"""Simplify validation-selected spline policies and compare closed-loop trajectories."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
import torch

from .building import Building
from .learning_curves import plot as plot_learning_curves
from .pilot import write_csv
from .train import Policy, PROTOCOL, evaluate

FEATURES = ["(21 - T_room_C) / 3", "(T_out_C - 3) / 12",
            "2 * previous_modulation - 1", "(T_lower_C - 18) / 3"]
KNOTS = [-0.5, 0.0, 0.5]
TERMS = [(j, knot) for j in range(4) for knot in [None, *KNOTS]]


def design(x):
    columns = [np.ones(len(x))]
    for j, knot in TERMS:
        columns.append(x[:, j] if knot is None else np.maximum(0, x[:, j]-knot))
    return np.column_stack(columns)


def exact_spline_weights(policy):
    """Convert each linear spline into a line plus three hinges on the clipped domain."""
    edges = policy.actor.values.detach().numpy().astype(float)
    slopes = np.diff(edges, axis=1) / 0.5
    intercept = policy.actor.bias.item() + (edges[:, 0] + slopes[:, 0]).sum()
    return np.r_[intercept, np.column_stack((slopes[:, 0], np.diff(slopes, axis=1))).ravel()]


def simplify(policy, train_x, val_x):
    # A degree-one spline on each edge has an exact linear-plus-hinges expansion.
    # Fit smaller submodels to KAN logits on training trajectories only.
    with torch.no_grad():
        train_y = policy.actor(torch.from_numpy(train_x)).numpy()
        val_y = (policy.actor(torch.from_numpy(val_x)).tanh().numpy()+1)/2
    train_design, val_design = design(train_x), design(val_x)

    def fit(cols):
        coef = np.linalg.lstsq(train_design[:, cols], train_y, rcond=1e-8)[0]
        action = (1 + np.tanh(val_design[:, cols] @ coef)) / 2
        error = action - val_y
        return coef, float(np.sqrt(np.mean(error**2))), float(max(abs(error)))

    # Start with the exact spline even if some knots had no training visits.
    coef = exact_spline_weights(policy)
    cols = list(range(len(coef)))
    exact_error = (1 + np.tanh(val_design @ coef)) / 2 - val_y
    rmse, peak = float(np.sqrt(np.mean(exact_error**2))), float(max(abs(exact_error)))
    while len(cols) > 1:
        candidates = []
        for term in cols[1:]:
            keep = [col for col in cols if col != term]
            weights, rms, worst = fit(keep)
            if rms <= PROTOCOL["formula_action_rmse_limit"] and worst <= PROTOCOL["formula_max_action_error"]:
                candidates.append((rms, worst, keep, weights))
        if not candidates:
            break
        rmse, peak, cols, coef = min(candidates, key=lambda item: (item[0], item[1]))
    if rmse > PROTOCOL["formula_action_rmse_limit"] or peak > PROTOCOL["formula_max_action_error"]:
        raise ValueError("Full symbolic expansion exceeds validation error limits")
    weights = np.zeros(1+len(TERMS))
    weights[cols] = coef
    return weights, dict(rmse=rmse, max_error=peak, terms=len(cols)-1)


def expression(weights):
    parts = [f"{weights[0]:.10g}"]
    for weight, (j, knot) in zip(weights[1:], TERMS):
        if weight:
            term = f"x{j+1}" if knot is None else f"max(0, x{j+1} - ({knot:g}))"
            parts.append(f"{weight:+.10g} * {term}")
    return "0.5 * (1 + tanh(" + " ".join(parts) + "))"


def extract_rule(building, policy):
    """Fit on three training trajectories and prune on the two validation trajectories."""
    train_x = np.concatenate([evaluate(building, d, policy.command)[0] for d in PROTOCOL["train_days"][:3]])
    val_x = np.concatenate([evaluate(building, d, policy.command)[0] for d in PROTOCOL["validation_days"]])
    weights, errors = simplify(policy, train_x, val_x)
    return weights, errors, train_x


def plot_edges(policy, weights, visits, target):
    grid = np.linspace(-1, 1, 100)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    knots = policy.actor.values.detach().numpy()
    for j, ax in enumerate(axes.flat):
        trained = np.interp(grid, np.linspace(-1, 1, 5), knots[j])
        simplified = grid*weights[1+4*j]
        for k, knot in enumerate(KNOTS):
            simplified += np.maximum(0, grid-knot)*weights[2+4*j+k]
        # Center both curves at zero. Constant offsets can move into the bias.
        ax.plot(grid, trained-knots[j, 2], label="KAN")
        ax.plot(grid, simplified-np.interp(0, grid, simplified), "--", label="Формула")
        ax.axvspan(visits[:, j].min(), visits[:, j].max(), color="grey", alpha=0.12)
        ax.set(xlabel=FEATURES[j], ylabel="Вклад в аргумент tanh")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    fig.savefig(target, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    if json.loads((folder/"config.json").read_text()) != PROTOCOL:
        raise ValueError("Unexpected protocol")
    plot_learning_curves(folder)
    torch.set_num_threads(1)
    building = Building()
    results = []
    formula_notes = ["# Символьные политики", "",
                     "Входы ограничены диапазоном [−1, 1] после преобразования.", ""]
    formula_notes.extend(f"- `x{i} = clip({name}, -1, 1)`" for i, name in enumerate(FEATURES, 1))
    try:
        for day in PROTOCOL["test_days"]:
            _, metrics = evaluate(building, day, None)
            results.append(dict(controller="PI", seed="", day=day, **metrics))
        for seed, kind in itertools.product(PROTOCOL["seeds"], ("MLP", "KAN")):
            policy = Policy(kind)
            policy.load_state_dict(torch.load(folder/"checkpoints"/f"{kind}-{seed}.pt", weights_only=True))
            controllers = {kind: policy.command}
            if kind == "KAN":
                weights, errors, train_x = extract_rule(building, policy)
                def formula(x):
                    return float((1 + np.tanh(design(x[None])[0] @ weights)) / 2)
                controllers["formula"] = formula
                formula_notes.extend(["", f"## Seed {seed}", "", f"`u = {expression(weights)}`", "",
                                      f"Слагаемых помимо константы — {errors['terms']}. "
                                      f"RMSE команды на валидации — {errors['rmse']:.4f}, "
                                      f"максимальная абсолютная ошибка — {errors['max_error']:.4f}."])
                plot_edges(policy, weights, train_x, folder/f"edges-{seed}.png")
            for controller, command in controllers.items():
                for day in PROTOCOL["test_days"]:
                    _, metrics = evaluate(building, day, command)
                    results.append(dict(controller=controller, seed=seed, day=day, **metrics))
        write_csv(folder/"test.csv", results)
        (folder/"formulas.md").write_text("\n".join(formula_notes)+"\n")
        for controller in ("PI", "MLP", "KAN", "formula"):
            rows = [r for r in results if r["controller"] == controller]
            print(controller, {k: round(float(np.mean([r[k] for r in rows])), 3)
                               for k in ("energy_kwh", "discomfort_kh", "variation")})
    finally:
        building.close()


if __name__ == "__main__":
    main()
