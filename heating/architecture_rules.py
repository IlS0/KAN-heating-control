"""Express trained KAN edges as linear interpolants and simplify on validation only."""
import numpy as np
import torch

from .train import SplineActor


def trim(grid, values, tol):
    """Keep enough vertices to bound vertical error at all original knots."""
    if tol == 0:
        return list(zip(grid.tolist(), values.tolist()))
    if np.ptp(values) <= 2 * tol:
        return [(0., float((values.min() + values.max()) / 2))]
    keep = {0, len(grid) - 1}
    segments = [(0, len(grid) - 1)]
    while segments:
        lo, hi = segments.pop()
        if hi <= lo + 1:
            continue
        line = np.interp(grid[lo+1:hi], grid[[lo, hi]], values[[lo, hi]])
        errors = abs(values[lo+1:hi] - line)
        j = lo + 1 + int(errors.argmax())
        if errors.max() > tol:
            keep.add(j)
            segments.extend(((lo, j), (j, hi)))
    return [(float(grid[i]), float(values[i])) for i in sorted(keep)]


def formula(actor, tol):
    if isinstance(actor, SplineActor):
        arrays = [(actor.values.detach().numpy()[:, :, None], [float(actor.bias.detach())])]
    else:
        arrays = [(layer.values.detach().numpy(), layer.bias.detach().tolist()) for layer in actor.layers]
    layers = []
    for values, biases in arrays:
        grid = np.linspace(-1., 1., values.shape[1])
        nodes = []
        for j, bias in enumerate(biases):
            edges = {}
            for i, vector in enumerate(values[:, :, j]):
                points = trim(grid, vector.astype(float), tol)
                if len(points) == 1:
                    bias += points[0][1]
                else:
                    edges[str(i + 1)] = points
            nodes.append(dict(bias=bias, edges=edges))
        layers.append(nodes)
    return layers


def commands(layers, states):
    x = np.asarray(states, dtype=float)
    for nodes in layers:
        outputs = []
        for node in nodes:
            z = np.full(x.shape[:-1], node["bias"])
            for index, points in node["edges"].items():
                grid, values = zip(*points)
                z += np.interp(x[..., int(index) - 1], grid, values)
            outputs.append(np.tanh(z))
        x = np.stack(outputs, axis=-1)
    return (1 + x[..., 0]) / 2


def complexity(layers):
    edges = [points for layer in layers for node in layer for points in node["edges"].values()]
    return len(edges), sum(map(len, edges))


def calibrate(policy, states, tolerances, rmse_limit, max_limit):
    def targets(x):
        with torch.no_grad():
            return (1 + policy.actor(torch.from_numpy(x)).tanh().numpy()) / 2

    exact = formula(policy.actor, 0)
    rng = np.random.default_rng(20261216)
    probe = np.vstack([states, rng.uniform(-1, 1, (4096, 4)).astype("float32")])
    np.testing.assert_allclose(commands(exact, probe), targets(probe), atol=1e-6, rtol=0)
    target = targets(states)
    feasible = []
    for tol in tolerances:
        rule = formula(policy.actor, tol)
        err = commands(rule, states) - target
        rmse, maximum = float(np.sqrt(np.mean(err ** 2))), float(abs(err).max())
        if rmse <= rmse_limit and maximum <= max_limit:
            edges, knots = complexity(rule)
            feasible.append(((knots, edges, rmse, tol), maximum, rule))
    (knots, edges, rmse, tol), maximum, rule = min(feasible, key=lambda a: a[0])
    return dict(exact=exact, rule=rule, tolerance=tol, knots=knots, edges=edges, rmse=rmse, maximum=maximum)
