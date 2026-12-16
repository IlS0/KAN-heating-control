"""Replay a fixed symbolic policy and the validation-selected MLP under matched weather."""
import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import sympy as sp

from .architecture_report import markdown_table
from .architecture_study import config, load
from .building import Building, DAY, STEP
from .paired_rl_report import read
from .pilot import write_csv
from .train import Policy
from .weekly import episode


def run(folder):
    cfg = config(folder)
    budget = folder.parent / cfg["budget_study"]
    fixed = config(folder.parent / cfg["fixed_formula"])
    details = json.loads((budget / f"formula-{fixed['actor']}-{fixed['seed']}.json").read_text())
    assert fixed["source"] == budget.name and details["episode"] == fixed["checkpoint_episode"]
    rule = sp.lambdify(sp.symbols("x_1:5"), details["expression"], modules="numpy")
    candidates = []
    for seed in config(budget)["seeds"]:
        state = load(budget / "checkpoints" / f"MLP-{seed}.pt")
        best = state["best"]
        assert state["episode"] == 1000 and best["score"] == min(r["validation_penalty"] for r in state["history"])
        candidates.append((best["score"], seed, best["episode"], best["policy"]))
    score, seed, selected_episode, weights = min(candidates, key=lambda row: row[:3])
    mlp = Policy("MLP").eval()
    mlp.load_state_dict(weights)
    controllers = [("Формула", lambda x: float(rule(*map(float, x)))), ("MLP", mlp.command)]
    columns = ["penalty", "energy_kwh", "discomfort_kh"]
    results, rows, averages = [], [], []
    test_days = cfg["test"]["start_days"]
    fig, axes = plt.subplots(2, len(test_days), sharex=True, sharey="row", figsize=(13, 5), layout="constrained")
    building = Building()
    try:
        for group in ("validation", "test"):
            spec = cfg[group]
            for i, day in enumerate(spec["start_days"]):
                for j, (name, command) in enumerate(controllers):
                    trace, m = episode(building, day, spec["days"], command)
                    clock = np.array([r["time_s"] for r in trace])
                    np.testing.assert_array_equal(clock, day*DAY + np.arange(1, spec["days"]*DAY//STEP+1)*STEP)
                    weather = np.array([[r[k] for k in ("outdoor_c", "lower_c", "upper_c")] for r in trace])
                    if j == 0:
                        reference = weather
                    else:
                        np.testing.assert_allclose(weather, reference, rtol=0, atol=1e-5)
                    if not np.isfinite(list(m.values())).all():
                        raise ValueError(f"Nonfinite result on day {day}")
                    if group == "test":
                        t = (clock-day*DAY)/DAY
                        if j == 0:
                            axes[0,i].fill_between(t, weather[:,1], weather[:,2], color="grey", alpha=.15, label="Комфорт")
                        for ax, field in zip(axes[:,i], ("zone_c", "modulation")):
                            ax.plot(t, [r[field] for r in trace], label=name, lw=1.2)
                        axes[0,i].set_title(f"Начало в день {day}")
                    results.append(dict(group=group, day=day, controller=name, **m))
                    rows.append(["48 ч" if group=="validation" else "Неделя", day, name, *[f"{m[k]:.2f}" for k in columns]])
            for name, _ in controllers:
                values = [r for r in results if r["group"]==group and r["controller"]==name]
                avg = [np.mean([r[k] for r in values]) for k in columns]
                if group == "validation" and name == "MLP":
                    np.testing.assert_allclose(avg[0], score, atol=1e-6)
                averages.append(["48 ч" if group=="validation" else "Неделя", name, *[f"{v:.2f}" for v in avg]])
    finally:
        building.close()
    count = 0
    for name, old_file, label in [("Формула", f"test-{fixed['actor']}-{fixed['seed']}.csv", "formula"),
                                  ("MLP", f"test-MLP-{seed}.csv", "best")]:
        current = [r for r in results if r["group"]=="test" and r["controller"]==name]
        old = {int(r["day"]):r for r in read(budget/old_file) if r["budget"]=="1000" and r["controller"]==label}
        for row in current:
            np.testing.assert_allclose([row[k] for k in columns], [float(old[row["day"]][k]) for k in columns],
                                       rtol=1e-6, atol=1e-6)
    for day in test_days:
        a, b = [r for r in results if r["day"]==day and r["group"]=="test"]
        count += int(a["energy_kwh"] <= (1+cfg["energy_margin"])*b["energy_kwh"] and
                     a["discomfort_kh"] <= b["discomfort_kh"] + cfg["discomfort_margin_kh_per_day"]*cfg["test"]["days"])
    axes[0,0].set_ylabel("Комната, °C")
    axes[1,0].set_ylabel("Команда насосу, 0–1")
    axes[0,0].legend()
    fig.supxlabel("Сутки с начала недели")
    fig.savefig(folder/"trajectories.png", dpi=150)
    plt.close(fig)
    write_csv(folder/"metrics.csv", results)
    headers = ["J", "кВт·ч", "Дискомфорт, °C·ч"]
    sections = ["# Формула против лучшей по валидации MLP",
                f"Зафиксирована [формула]({('../'+budget.name+'/formulas.md')}) pykan 4–1, сетка 5, сид "
                f"{fixed['seed']}, эпизод {details['episode']}. Среди трёх MLP-PPO 4–4–1 за 1000 эпизодов "
                f"минимальный средний валидационный J равен {score:.2f} у сида {seed} на эпизоде {selected_episode}. "
                "Обе политики управляли отдельно каждым шагом симулятора после одинакового прогрева.",
                markdown_table(["Период", "Контроллер", *headers], averages),
                markdown_table(["Период", "День", "Контроллер", *headers], rows),
                f"Формула уложилась в оба допуска относительно MLP на {count} из {len(test_days)} недель "
                "(энергия до +5%, дискомфорт до +3,5 °C·ч за неделю). "
                "J = кВт·ч + 5 × дискомфорт в °C·ч + 0,03 × сумма изменений команды. "
                "Два валидационных периода использованы при выборе MLP. Три тестовые недели ранее использовались "
                "для оценки архитектур. Результат относится к этой паре контроллеров и этому зданию.",
                "![Температура и модуляция насоса](trajectories.png)",
                "Воспроизведение в окружении tatneft из корня проекта после запуска исходного исследования.",
                f"```bash\nbash heating/run.sh heating.formula_vs_mlp {folder}\n```"]
    (folder/"summary.md").write_text("\n\n".join(sections)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    run(parser.parse_args().folder)
