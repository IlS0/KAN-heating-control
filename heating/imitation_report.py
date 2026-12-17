"""Summarize paired closed-loop comparisons after PI pretraining."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np
import torch

from .building import DAY, STEP
from .evaluate import FEATURES
from .imitation import imitation_weights, validate_design
from .learning_curves import plot as plot_learning_curves
from .pilot import totals
from .train import Policy, penalty
from .weekly import load_policy

NAMES = {"PI": "Встроенный PI", "hold": "Удержание команды", "BC": "Имитация PI",
         "direct": "KAN-PPO с нуля", "warm": "Имитация + PPO", "formula": "Символьное правило"}


def read_records(folder, cfg):
    records, weather = {}, {}
    for seed in [None, *cfg["seeds"]]:
        with (folder / f"results-{seed}.csv").open() as stream:
            for row in csv.DictReader(stream):
                day, name = int(row["day"]), row["controller"]
                assert row["seed"] == ("" if seed is None else str(seed))
                trace = np.genfromtxt(folder / f"trace-{name}-{seed}-{day}.csv",
                                      delimiter=",", names=True)
                times = np.arange(1, cfg["test_duration_days"] * DAY // STEP + 1) * STEP + day * DAY
                np.testing.assert_array_equal(trace["time_s"], times)
                np.testing.assert_allclose(trace["outdoor_c"], weather.setdefault(day, trace["outdoor_c"]),
                                           rtol=0, atol=1e-6)
                np.testing.assert_allclose(trace["discomfort_kh"], trace["overheating_kh"]+trace["underheating_kh"],
                                           atol=1e-9)
                metrics = totals(trace)
                metrics.update(penalty=penalty(metrics), peak_c=max(trace["zone_c"]),
                               overheating_kh=sum(trace["overheating_kh"]), underheating_kh=sum(trace["underheating_kh"]))
                for k, v in metrics.items():
                    assert np.isfinite(v)
                    np.testing.assert_allclose(v, float(row[k]))
                key = (name, seed, day)
                if key in records:
                    raise ValueError(f"Duplicated record: {key}")
                records[key] = metrics
    expected = {(name, seed, day) for name in NAMES for day in cfg["test_start_days"]
                for seed in ([None] if name in ("PI", "hold", "BC") else cfg["seeds"])}
    if records.keys() != expected:
        raise ValueError("Incomplete paired evaluation")
    return records


def render_plot(folder, records, cfg):
    fig, axes = plt.subplots(1, len(cfg["test_start_days"]), figsize=(13, 4), layout="constrained")
    for day, ax in zip(cfg["test_start_days"], axes):
        for name, marker in zip(NAMES, ("*", "x", "s", "^", "o", "+")):
            points = [v for (kind, _, d), v in records.items() if d == day and kind == name]
            ax.scatter([m["energy_kwh"] for m in points], [m["discomfort_kh"] for m in points],
                       marker=marker, s=68, label=NAMES[name])
        ax.set(title=f"Неделя с дня {day}", xlabel="Электроэнергия, кВт·ч")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Дискомфорт, °C·ч")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(folder / "energy-comfort.png", dpi=155)
    plt.close(fig)


def temperature_response(folder, cfg):
    copied = Policy("KAN")
    copied.actor.load_state_dict(imitation_weights(folder))
    policies = [("Имитация PI", copied)]
    policies.extend((f"PPO, seed {seed}", load_policy(folder, "KAN", seed)) for seed in cfg["seeds"])
    temperatures = np.linspace(18, 24, 121)
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4), layout="constrained")
    for ax, previous in zip(axes, (0.25, 0.75)):
        # Outdoor 3 °C, active lower comfort bound 21 °C.
        states = np.column_stack(((21-temperatures)/3, np.zeros_like(temperatures),
                                  np.full_like(temperatures, 2*previous-1), np.ones_like(temperatures)))
        with torch.no_grad():
            for name, policy in policies:
                actions = (1 + policy.actor(torch.tensor(states, dtype=torch.float32)).tanh()) / 2
                ax.plot(temperatures, actions.numpy(), label=name)
        ax.axvline(21, ls=":", color="0.5")
        ax.set(xlabel="Температура помещения, °C", title=f"Предыдущая команда {previous:.2f}", ylim=(0, 1))
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("Команда компрессора")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(folder / "temperature-response.png", dpi=155)
    plt.close(fig)


def report(folder):
    cfg = json.loads((folder / "config.json").read_text())
    validate_design(folder, cfg)
    plot_learning_curves(folder)
    records = read_records(folder, cfg)
    render_plot(folder, records, cfg)
    temperature_response(folder, cfg)
    diag = json.loads((folder / "fit.json").read_text())
    val = diag["validation"]
    summary = ["# Начальная политика KAN по демонстрациям PI", "",
               "Условия для всех контроллеров — один объект BOPTEST, недели с дней "
               + ", ".join(map(str, cfg["test_start_days"]))
               + ", сутки прогрева PI и шаг управления 15 минут. Погода попарно совпала на всех 672 шагах. "
               "Сохранены свойства исходного PPO, включая случайную инициализацию критика, seed, "
               "6144 перехода на обучение и выбор весов по прежним валидационным дням. "
               "Предобучение дополнительно использовало 1920 размеченных переходов PI из десяти "
               "обучающих периодов. Один общий предобученный актор использован для всех трёх seed. "
               "Размер сети и ограничения входов сохранены.", "",
               f"Имитация обучена на {diag['device']}. На {val['rows']} валидационных переходах RMSE "
               f"по модуляции составила {val['imitation_rmse']:.4f}, а для повторения предыдущего "
               f"действия — {val['persistence_rmse']:.4f}. Цель имитации — модуляция PI к концу "
               "следующего интервала. Встроенный PI регулирует непрерывно, а агент выдаёт одну команду на интервал.",
               "", "## Результаты за семь суток", "",
               "| Политика | кВт·ч | Дискомфорт, °C·ч | Выше диапазона, °C·ч | Ниже, °C·ч | J | Пик, °C |",
               "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name in NAMES:
        selected = [m for (kind, _, _), m in records.items() if kind == name]
        stats = [np.mean([m[k] for m in selected]) for k in
                 ("energy_kwh", "discomfort_kh", "overheating_kh", "underheating_kh", "penalty")]
        peak = max(m["peak_c"] for m in selected)
        summary.append("| " + NAMES[name] + " | " + " | ".join(f"{n:.2f}" for n in [*stats, peak]) + " |")
    summary += ["", "Приведены средние по неделям и доступным seed. Пик — максимум среди всех "
                "измерений данной стратегии на 15-минутной сетке. J = энергия + 5 × дискомфорт "
                "+ 0,03 × сумма изменений команды. Удержание повторяет последнюю применённую команду "
                "с момента передачи управления от PI. [Энергия и комфорт по неделям](energy-comfort.png)", "",
                "## Проверка заранее заданных критериев", "",
                "| Seed | День | Изменение энергии против PPO с нуля, % | Дискомфорт: с нуля → с имитацией, °C·ч | "
                "Снижение J против одной имитации, % | Формула: Δ энергии, % | Формула: Δ дискомфорта, °C·ч/сут |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    counts = np.zeros(3, dtype=int)
    rules = ["# Правила KAN после предобучения и PPO", "",
             "Нормировка входов и правило вычисления модуляции согласованы с кодом оценки.", ""]
    rules += [f"- `x{i} = clip({feature}, -1, 1)`" for i, feature in enumerate(FEATURES, 1)]
    rules += ["", "Для комнатного входа узлам −0,5, 0 и 0,5 соответствуют 22,5, 21 и 19,5 °C. "
              "На графике показаны сечения исходных политик при наружной температуре 3 °C, нижней "
              "границе комфорта 21 °C и двух предыдущих командах. "
              "[Зависимость модуляции от температуры помещения](temperature-response.png)"]
    for seed in cfg["seeds"]:
        rule = json.loads((folder / f"rule-{seed}.json").read_text())
        rules += ["", f"## Seed {seed}", "", f"`u = {rule['expression']}`", "",
                  f"Слагаемых помимо константы — {rule['terms']}. На валидационных траекториях KAN "
                  f"RMSE команды равна {rule['rmse']:.4f}, максимум абсолютной ошибки — {rule['max_error']:.4f}."]
        for day in cfg["test_start_days"]:
            warm, direct, formula = (records[k, seed, day] for k in ("warm", "direct", "formula"))
            bc = records["BC", None, day]
            extra = 100 * (warm["energy_kwh"] / direct["energy_kwh"] - 1)
            gain = 100 * (1 - warm["penalty"] / bc["penalty"])
            formula_energy = 100 * (formula["energy_kwh"] / warm["energy_kwh"] - 1)
            formula_discomfort = (formula["discomfort_kh"] - warm["discomfort_kh"]) / cfg["test_duration_days"]
            counts += [direct["discomfort_kh"] > 0 and warm["discomfort_kh"] <= 0.8*direct["discomfort_kh"] and extra <= 5,
                       gain >= 5, formula_energy <= 5 and formula_discomfort <= 0.5]
            summary.append(f"| {seed} | {day} | {extra:+.2f} | {direct['discomfort_kh']:.2f} → "
                           f"{warm['discomfort_kh']:.2f} | {gain:+.2f} | {formula_energy:+.2f} | {formula_discomfort:+.2f} |")
    summary += ["", f"- Предобучение перед PPO снизило дискомфорт минимум на 20% относительно PPO с нуля "
                f"при росте энергии до 5% в {counts[0]} из 9 пар (порог 6).",
                f"- Дообучение PPO снизило J минимум на 5% относительно одной имитации в {counts[1]} из 9 пар (порог 6).",
                f"- Символьные правила уложились в допуски относительно KAN в {counts[2]} из 9 пар (порог 9). "
                "[Выражения для каждого seed](formulas.md)", "", "## Воспроизведение", "",
                f"При активном окружении tatneft из корня проекта задайте `folder={folder}`. "
                f"Веса исходной KAN воспроизводятся по [протоколу пилота](../{cfg['source']}/summary.md). "
                "FMPy и FMU устанавливаются по [инструкции по подготовке среды](../../README.md#воспроизведение). "
                "Команды ниже сохраняют сырые траектории и веса локально.", "",
                "```bash", 'bash heating/run.sh heating.imitation "$folder" demos',
                'bash heating/run.sh heating.imitation "$folder" fit --device cuda',
                'bash heating/run.sh heating.imitation "$folder" test', 'for seed in 11 23 47; do',
                '    bash heating/run.sh heating.imitation "$folder" train --seed "$seed"',
                '    bash heating/run.sh heating.imitation "$folder" test --seed "$seed"', "done",
                'bash heating/run.sh heating.imitation_report "$folder"', "```", "",
                "PPO и физическая модель работали на CPU. Результат ограничен одним зданием и тремя "
                "непересекающимися неделями одного погодного года. Девять попарных проверок включают повторное "
                "использование той же погоды для разных seed."]
    (folder / "summary.md").write_text("\n".join(summary) + "\n")
    (folder / "formulas.md").write_text("\n".join(rules) + "\n")
    print("Paired counts:", counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
