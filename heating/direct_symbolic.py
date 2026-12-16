"""Extract and execute native symbolic expressions from trained PPO actors."""
import argparse
from pathlib import Path

import numpy as np
import sympy as sp
import torch

from .architecture_report import markdown_table
from .architecture_study import config, load, policy_for
from .building import Building
from .pilot import write_csv
from .train import evaluate
from .weekly import episode


@torch.no_grad()
def export(actor):
    exprs, symbols = actor.net.symbolic_formula()
    formula = (1 + sp.tanh(exprs[0] + float(actor.bias))) / 2
    return formula, sp.lambdify(symbols, formula, modules="numpy", cse=True)


@torch.no_grad()
def symbolize(actor, samples, candidates, weight_simple):
    net = actor.net
    net.symbolic_enabled = True
    net.save_act = True
    net(samples)
    net.auto_symbolic(lib=candidates, weight_simple=weight_simple)
    if any(layer.mask.count_nonzero() for layer in net.act_fun):
        raise ValueError("Not all numerical edges were symbolized")
    net.save_act = False


def extract(actor, cfg):
    if actor.net.depth != 1 or tuple(actor.net.act_fun[0].mask.shape) != (4, 1):
        raise ValueError("This per-edge calibration requires a single-layer 4–1 actor")
    # In a single additive layer, each edge sees only its own scalar coordinate.
    grid = torch.linspace(*cfg["calibration_domain"], cfg["calibration_points_per_edge"])
    symbolize(actor, grid[:, None].repeat(1, 4), cfg["candidates"], cfg["weight_simple"])
    return export(actor)


def run(folder):
    cfg = config(folder)
    arm = folder.parent / cfg["source_arm"]
    torch.set_num_threads(1)
    pairs, seed_rows = [], []
    formulas = ["# Формулы самого PPO-агента",
                "x₁=(21−Tкомн)/3, x₂=(Tнар−3)/12, x₃=2uпред−1, x₄=(Tниж−18)/3. "
                "Все признаки ограничены диапазоном [−1,1], температуры в °C. "
                "u — доля максимальной команды насосу."]
    building = Building()
    try:
        for seed in cfg["seeds"]:
            policy = policy_for(config(arm), seed)
            best = load(arm/"checkpoints"/f"resume-KAN-{seed}.pt")["best"]
            policy.load_state_dict(best["policy"])
            states = np.concatenate([evaluate(building, d, policy.command)[0] for d in cfg["validation_days"]])
            with torch.no_grad():
                x = torch.from_numpy(states)
                original = (1 + policy.actor(x).tanh().numpy()) / 2
            # Restore the frozen checkpoint on a separate instance for paired plant tests.
            symbolic = policy_for(config(arm), seed)
            symbolic.load_state_dict(best["policy"])
            formula, command = extract(symbolic.actor, cfg)
            action = command(*states.astype(float).T)
            with torch.no_grad():
                export_error = np.max(abs(action - (1 + symbolic.actor(x).tanh().numpy()) / 2))
            if not np.isfinite(export_error) or export_error > 1e-5:
                raise ValueError(f"Native/standalone symbolic outputs differ by {export_error}")
            rmse = float(np.mean((action-original)**2)**0.5)
            seed_rows.append([seed,best["episode"],f"{rmse:.5f}",f"{export_error:.2g}"])
            formulas += [f"## Seed {seed}, эпизод {best['episode']}",f"```text\nu = {formula}\n```"]
            for day in cfg["days"]:
                reference, a = episode(building, day, cfg["duration_days"], policy.command)
                executed, b = episode(building, day, cfg["duration_days"], lambda s: float(command(*s.astype(float))))
                np.testing.assert_allclose([r["outdoor_c"] for r in reference], [r["outdoor_c"] for r in executed],
                                           rtol=0, atol=1e-5)
                pairs.append(dict(seed=seed, day=day, actor_j=a["penalty"], formula_j=b["penalty"],
                                  actor_energy=a["energy_kwh"], formula_energy=b["energy_kwh"],
                                  actor_discomfort=a["discomfort_kh"], formula_discomfort=b["discomfort_kh"],
                                  ok=b["energy_kwh"]<=1.05*a["energy_kwh"] and b["discomfort_kh"]<=a["discomfort_kh"]+3.5))
    finally:
        building.close()
    write_csv(folder/"weekly.csv",pairs)
    (folder/"formulas.md").write_text("\n\n".join(formulas)+"\n")
    stats = [[label,*[f"{np.mean([p[tag+'_'+m] for p in pairs]):.2f}" for m in ["j","energy","discomfort"]]]
             for tag,label in [("actor","Численная политика"),("formula","Формула")]]
    passed = sum(p["ok"] for p in pairs)
    sections = ["# Формула из политики, обученной по награде",
                f"Источник — [актор pykan 4–1](../{arm.name}/summary.md). PPO обучал его в BOPTEST по штрафу "
                "за электричество, дискомфорт и изменение команды. Для каждого сида взят ранее выбранный "
                "по валидации чекпоинт. На четырёх обученных рёбрах вызван встроенный auto_symbolic(). "
                "Для каждого одномерного ребра использовано 257 равноотстоящих входов на [−1,1]. "
                "К выражению symbolic_formula() добавлено обученное смещение актора и применено преобразование "
                "команды (1+tanh(z))/2. Для недельного теста команды вычисляло автономное выражение.",
                markdown_table(["Seed","Эпизод","RMSE команды к исходной KAN, валидация",
                                "Макс. ошибка экспорта к символьной сети"],seed_rows),
                markdown_table(["Контроллер","Штраф за неделю","кВт·ч за неделю","Дискомфорт, °C·ч за неделю"],stats),
                f"Обе границы (+5% энергии, +3,5 °C·ч дискомфорта) соблюдены в {passed}/{len(pairs)} пар "
                "при критерии 9/9. Три сида и три ранее использованные недели одного здания.",
                markdown_table(["Seed","День","J агента","J формулы","Δ кВт·ч","Δ °C·ч","В допуске"],
                               [[p["seed"],p["day"],f"{p['actor_j']:.2f}",f"{p['formula_j']:.2f}",
                                 f"{p['formula_energy']-p['actor_energy']:+.2f}",
                                 f"{p['formula_discomfort']-p['actor_discomfort']:+.2f}",
                                 "да" if p["ok"] else "нет"] for p in pairs]),
                "[Формулы](formulas.md). Для воспроизведения нужны conda tatneft, pykan 0.2.8, SymPy, "
                "PyTorch, NumPy, FMPy, исходные чекпоинты и FMU BOPTEST предыдущей серии.",
                f"```bash\nbash heating/run.sh heating.direct_symbolic {folder}\n```"]
    (folder/"summary.md").write_text("\n\n".join(sections)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    run(parser.parse_args().folder)
