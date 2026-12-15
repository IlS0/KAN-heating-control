"""Verify the paired weekly runs and render the retained research artifacts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import CenteredNorm

from .building import DAY, STEP
from .pilot import totals
from .train import penalty

METRICS = ("energy_kwh", "discomfort_kh", "variation", "penalty")
NAMES = {"PI": "PI", "constant": "Постоянная команда", "KAN": "KAN",
         "formula": "Формула", "MLP": "MLP", "fixed_room": "KAN с фиксированной температурой"}


def verified_runs(folder, config, weather):
    results = {}
    with (folder / "weekly.csv").open() as stream:
        for record in csv.DictReader(stream):
            name = record["controller"]
            day = int(record["day"])
            seed = int(record["seed"]) if record["seed"] else None
            key = name, seed, day
            if key in results:
                raise ValueError(f"Duplicate episode {key}")
            with (folder / f"{name}-{seed}-{day}.csv").open() as series:
                rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(series)]
            expected_times = day * DAY + STEP * np.arange(1, config["duration_days"] * DAY // STEP + 1)
            np.testing.assert_array_equal([row["time_s"] for row in rows], expected_times)
            temperatures = [row["outdoor_c"] for row in rows]
            np.testing.assert_allclose(temperatures, weather.setdefault(day, temperatures), atol=1e-6, rtol=0)
            metrics = totals(rows)
            metrics["penalty"] = penalty(metrics)
            values = np.array([metrics[k] for k in METRICS])
            assert np.isfinite(values).all() and (values >= 0).all()
            np.testing.assert_allclose(values, [float(record[k]) for k in METRICS])
            results[key] = values
    return results


def figure(folder, matrices, titles, labels, config):
    rows = len(matrices) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(10, 3.7*rows), layout="constrained")
    for ax, data, title, label in zip(axes.flat, matrices, titles, labels):
        im = ax.imshow(data, cmap="RdBu_r", norm=CenteredNorm(halfrange=max(abs(data).max(), 0.1)))
        for (i, j), value in np.ndenumerate(data):
            light = abs(value) > 0.6 * im.norm.halfrange
            ax.text(j, i, f"{value:+.1f}", ha="center", va="center", color="white" if light else "black")
        ax.set(xticks=range(len(config["test_start_days"])), xticklabels=config["test_start_days"],
               yticks=range(len(config["seeds"])), yticklabels=config["seeds"], xlabel="Начальный день",
               ylabel="Seed", title=title)
        fig.colorbar(im, ax=ax, shrink=0.76, label=label)
    fig.savefig(folder / "pairs.png", dpi=155)
    plt.close(fig)


def warm_week(folder, day, seeds, outdoor_mean):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    maxima = {}
    for label, seed in [("PI", None), *(("KAN", s) for s in seeds)]:
        with (folder / f"{label}-{seed}-{day}.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        hours = [(float(r["time_s"]) - day * DAY) / 3600 for r in rows]
        zone = [float(r["zone_c"]) for r in rows]
        legend = label if seed is None else f"{label}, seed {seed}"
        maxima[legend] = max(zone)
        if seed is None:
            axes[0].fill_between(hours, [float(r["lower_c"]) for r in rows],
                                 [float(r["upper_c"]) for r in rows], step="pre",
                                 color="green", alpha=0.1, label="Комфорт")
        axes[0].plot(hours, zone, lw=1.3, label=legend)
        axes[1].plot(hours, [float(r["modulation"]) for r in rows], lw=1.2)
    axes[0].set(title=f"Неделя с дня {day}, снаружи в среднем {outdoor_mean:.1f} °C",
                ylabel="В помещении, °C")
    axes[0].legend(ncol=3)
    axes[1].set(xlabel="Часы с начала недели", ylabel="Модуляция")
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.savefig(folder / "warm-week.png", dpi=155)
    plt.close(fig)
    return maxima


def report(folder):
    config = json.loads((folder / "config.json").read_text())
    ablation = "weekly_experiment" in config
    reference = folder.parent / config["weekly_experiment"] if ablation else folder
    config = json.loads((reference / "config.json").read_text())
    weather = {}
    results = verified_runs(reference, config, weather)
    if ablation:
        results.update(verified_runs(folder, config, weather))
    seeds, days = config["seeds"], config["test_start_days"]

    def cube(name):
        return np.array([[results[name, None if name in ("PI", "constant") else seed, day]
                          for day in days] for seed in seeds])

    with (reference / "validation.csv").open() as stream:
        winner = min(csv.DictReader(stream), key=lambda r: (float(r["validation_penalty"]), float(r["modulation"])))
    sections = ["# " + ("Вклад обратной связи по комнатной температуре" if ablation
                         else "Перенос политик на новые недельные периоды"),
                "", f"Дни начала — {', '.join(map(str, days))}. Каждый эпизод длится семь суток "
                "после одного дня прогрева встроенным PI. За каждый эпизод проверены 672 шага "
                "по 15 минут и совпадение наружной температуры для попарных сравнений. "
                f"Постоянная модуляция {float(winner['modulation']):g} выбрана из десяти значений по минимуму "
                "суммарного штрафа на двух прежних валидационных эпизодах. "
                "Штраф J = E + 5D + 0,03V включает кВт·ч электроэнергии, градусо-часы дискомфорта "
                "и сумму абсолютных изменений команды.",
                "", "## Средние результаты за неделю", "",
                "| Контроллер | Энергия, кВт·ч | Дискомфорт, °C·ч | Изменения команды | Штраф J |",
                "| --- | ---: | ---: | ---: | ---: |"]
    names = ("KAN", "fixed_room", "constant") if ablation else ("PI", "constant", "MLP", "KAN", "formula")
    for name in names:
        means = cube(name).mean(axis=(0, 1))
        sections.append(f"| {NAMES[name]} | " + " | ".join(f"{n:.2f}" for n in means) + " |")
    sections += ["", "Каждая неделя имеет одинаковый вес. Для обученных стратегий усреднены три seed. "
                 "PI и постоянная команда оценены по одному разу на каждую неделю.", "", "## Парная проверка", ""]
    if ablation:
        bound = 100 * config["feedback_minimum_penalty_reduction"]
        fixed = cube("fixed_room")[:, :, 3]
        constant = cube("constant")[:, :, 3]
        actual = cube("KAN")[:, :, 3]
        gains = [100 * (1 - actual / baseline) for baseline in (fixed, constant)]
        passed = (gains[0] >= bound) & (gains[1] >= bound)
        count = int(passed.sum())
        required = config["feedback_required_pairs"]
        verdict = "Критерий выполнен" if count >= required else "Критерий не выполнен"
        sections += [f"{verdict}. Снижение J минимум на {bound:g}% одновременно относительно "
                     f"обеих базовых стратегий достигнуто в {count} из {passed.size} пар при пороге {required}. "
                     "В варианте с отключённым датчиком политика получает 21 °C на каждом шаге. "
                     "Дискомфорт рассчитывается по фактической температуре здания.",
                     "", "| Seed | День | Снижение J против фикс. датчика, % | Против константы, % |",
                     "| ---: | ---: | ---: | ---: |"]
        for i, seed in enumerate(seeds):
            for j, day in enumerate(days):
                sections.append(f"| {seed} | {day} | {gains[0][i,j]:+.2f} | {gains[1][i,j]:+.2f} |")
        figure(folder, gains, ["Отключение комнатного датчика", "Постоянная модуляция"],
               ["Снижение J, %", "Снижение J, %"], config)
    else:
        matrices, titles, labels = [], [], []
        for candidate, base, required in [("KAN", "MLP", config["kan_vs_mlp_required_pairs"]),
                                          ("formula", "KAN", config["formula_vs_kan_required_pairs"])]:
            model, baseline = cube(candidate), cube(base)
            de = 100 * (model[:, :, 0] / baseline[:, :, 0] - 1)
            dd = (model[:, :, 1] - baseline[:, :, 1]) / config["duration_days"]
            passed = (de <= 100*config["energy_margin_fraction"]) & (dd <= config["discomfort_margin_kh_per_day"])
            verdict = "Критерий выполнен" if passed.sum() >= required else "Критерий не выполнен"
            sections += [f"**{NAMES[candidate]} относительно {NAMES[base]}.** {verdict}. В допуски "
                         f"по энергии (+5%) и дискомфорту (+0,5 °C·ч/сутки) уложились {passed.sum()} "
                         f"из {passed.size} пар при пороге {required}.",
                         "", "| Seed | День | Разница энергии, % | Разница дискомфорта, °C·ч/сутки |",
                         "| ---: | ---: | ---: | ---: |"]
            for i, seed in enumerate(seeds):
                for j, day in enumerate(days):
                    sections.append(f"| {seed} | {day} | {de[i,j]:+.2f} | {dd[i,j]:+.2f} |")
            sections.append("")
            matrices.extend([de, dd])
            titles.extend([f"{NAMES[candidate]} относительно {NAMES[base]}"] * 2)
            labels.extend(["Изменение энергии, %", "Изменение дискомфорта, °C·ч/сутки"])
        figure(folder, matrices, titles, labels, config)
        warmest = max(days, key=lambda day: np.mean(weather[day]))
        maxima = warm_week(folder, warmest, seeds, np.mean(weather[warmest]))
        sections += ["", "## Температура на самой тёплой тестовой неделе", "",
                     f"На неделе с дня {warmest} средняя наружная температура составила "
                     f"{np.mean(weather[warmest]):.1f} °C. "
                     "Максимумы комнатной температуры по траекториям — "
                     + ", ".join(f"{label} ({value:.1f} °C)" for label, value in maxima.items())
                     + ". Комнатный вход политик ограничен снизу значением −1 при 24 °C. "
                     "Дальнейший рост температуры на этом входе уже неразличим. Влияние самого "
                     "ограничения потребовало бы отдельного эксперимента. [График](warm-week.png)"]
    sections += ["", "## Границы вывода", "",
                 "Три недели относятся к одному погодному году и одному зданию. Seed отражают разброс "
                 "обучения при тех же погодных условиях. Допуски — инженерные критерии пилота. "
                 "Результат не устанавливает статистическую эквивалентность для других зданий.",
                 "", "## Воспроизведение", "",
                 f"Исходные веса и опубликованные правила — [пилот](../{config['source']}/summary.md). "
                 "При отсутствии локальных весов повторите обучение для трёх seed по конфигурации пилота. "
                 f"Из корня проекта в окружении tatneft выполните `bash heating/run.sh heating.weekly {folder}` "
                 f"и `bash heating/run.sh heating.weekly_report {folder}`. "
                 + (f"Предварительно воспроизведите [недельную оценку](../{reference.name}/summary.md). " if ablation else "")
                 + "Расчёты выполняются на CPU. Версия FMU зафиксирована по SHA-256 в недельной конфигурации."]
    (folder / "summary.md").write_text("\n".join(sections) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
