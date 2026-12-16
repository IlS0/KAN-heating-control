"""Export native cubic KAN edges and fit compact polynomial controls on rollout states."""
import numpy as np
from scipy.interpolate import BSpline
from scipy.special import expit
from sklearn.preprocessing import PolynomialFeatures
import torch


def as_array(tensor):
    return tensor.detach().cpu().double().numpy()


def exact_rule(actor):
    layers = []
    if actor.library == "pykan":
        for i, layer in enumerate(actor.net.act_fun):
            for scales, biases in [(actor.net.node_scale, actor.net.node_bias),
                                   (actor.net.subnode_scale, actor.net.subnode_bias)]:
                if not torch.all(scales[i] == 1) or not torch.all(biases[i] == 0):
                    raise ValueError("Unexpected pykan affine transform")
            weight = layer.scale_base * layer.mask
            coeff = layer.coef * (layer.scale_sp * layer.mask).unsqueeze(-1)
            layers.append((layer.grid, weight, coeff))
    else:
        for layer in actor.net.layers:
            layers.append((layer.grid, layer.base_weight.T, layer.scaled_spline_weight.transpose(0, 1)))
    return dict(bias=float(actor.bias.detach()), layers=[
        dict(grid=as_array(grid).tolist(), base=as_array(base).tolist(), coef=as_array(coef).tolist())
        for grid, base, coef in layers])


def exact_command(rule, states):
    x = np.asarray(states, dtype=float)
    for layer in rule["layers"]:
        base = np.asarray(layer["base"])
        coeff = np.asarray(layer["coef"])
        y = (x * expit(x)) @ base
        for i, grid in enumerate(layer["grid"]):
            basis = []
            for j in range(coeff.shape[-1]):
                b = BSpline.basis_element(grid[j:j+5], extrapolate=False)
                basis.append(np.nan_to_num(b(x[..., i])))
            y += np.stack(basis, axis=-1) @ coeff[i].T
        x = y
    return (1 + np.tanh(rule["bias"] + x[..., 0])) / 2


def polynomial_logits(rule, states):
    x = np.asarray(states)
    terms = np.prod(np.power(x[..., None, :], np.asarray(rule["powers"])), axis=-1)
    return terms @ np.asarray(rule["coef"])


def poly_command(rule, states):
    return (1 + np.tanh(polynomial_logits(rule, states))) / 2


def fit_rules(actor, fit_states, val_states, config, protocol):
    @torch.no_grad()
    def logits(states):
        return as_array(actor(torch.from_numpy(states)))

    probe = np.vstack([val_states, np.random.default_rng(42).uniform(-1, 1, (4096, 4)).astype("float32")])
    exact = exact_rule(actor)
    diff = np.abs(exact_command(exact, probe) - (1 + np.tanh(logits(probe))) / 2)
    if diff.max() > 5e-6:
        raise ValueError(f"Exact edge reconstruction error {diff.max()}")
    target = (1 + np.tanh(logits(val_states))) / 2
    fit_y = logits(fit_states)
    candidates = []
    for degree in config["formula_degrees"]:
        poly = PolynomialFeatures(degree)
        design = poly.fit_transform(fit_states.astype(float))
        # Fixed minimum-norm fit, including when a schedule feature takes few distinct values.
        coef = np.linalg.lstsq(design, fit_y, rcond=1e-8)[0]
        rule = dict(degree=degree, powers=poly.powers_.tolist(), coef=coef.tolist())
        diff_action = abs(poly_command(rule, val_states) - target)
        rule.update(rmse=float(np.sqrt(np.mean(diff_action**2))), maximum=float(diff_action.max()))
        rule["feasible"] = (rule["rmse"] <= protocol["formula_action_rmse_limit"] and
                            rule["maximum"] <= protocol["formula_max_action_error"])
        candidates.append(rule)
    selected = min(candidates, key=lambda r: (not r["feasible"], r["degree"] if r["feasible"] else r["rmse"]))
    return dict(exact=exact, exact_max=float(diff.max()), compact=selected)
