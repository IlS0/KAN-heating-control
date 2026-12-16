"""Extract and evaluate interpretable controllers from the long KAN-PPO runs."""
import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from .building import Building
from .evaluate import FEATURES, design, exact_spline_weights, expression, extract_rule, plot_edges
from .long_report import read_rows, report
from .pilot import write_csv
from .train import Policy
from .weekly import episode

METRICS = ("energy_kwh", "discomfort_kh", "variation", "penalty")


def matched_results(folder, cfg):
    other = folder.parent / cfg["mlp_control"]
    control_cfg = json.loads((other / "config.json").read_text())
    for key in ("source", "seeds", "episode_budget", "reference_budget", "validation_every",
                "test_start_days", "test_duration_days"):
        if control_cfg[key] != cfg[key]:
            raise ValueError(f"Unmatched control configuration: {key}")
    pairs = {}
    for seed in cfg["seeds"]:
        for name, directory in (("KAN", folder), ("MLP", other)):
            selected = [r for r in read_rows(directory / f"test-{seed}.csv") if r["budget"] == "extended"]
            if sorted(int(r["day"]) for r in selected) != sorted(cfg["test_start_days"]):
                raise ValueError(f"Missing test weeks for {name}, seed {seed}")
            for row in selected:
                assert int(row["seed"]) == seed
                pairs[name, seed, int(row["day"])] = {k: float(row[k]) for k in METRICS}
    return pairs


def interpret(folder):
    cfg = json.loads((folder / "config.json").read_text())
    seeds, days = cfg["seeds"], cfg["test_start_days"]
    pairs = matched_results(folder, cfg)
    formulas = ["# Правила управления отоплением после обучения KAN-PPO", "",
                "Команда u задаёт модуляцию компрессора в диапазоне от 0 до 1. Входы выражены через наблюдения симулятора.", ""]
    formulas += [f"- `x{i} = clip({feature}, -1, 1)`" for i, feature in enumerate(FEATURES, 1)]
    formulas += ["", "Полное выражение получено алгебраическим раскрытием линейных сплайнов. Коэффициенты "
                 "округлены для печати. Для упрощённого правила оставлены только выбранные слагаемые. "
                 "Именно упрощённое правило отдельно управляет зданием в тесте.",
                 "", "Для x1 узлы −0,5, 0 и 0,5 соответствуют комнатным температурам 22,5, 21 и 19,5 °C. "
                 "В таблицах ниже приведены сечения полученной формулы при наружной температуре 3 °C "
                 "и нижней границе комфорта 21 °C. Все значения — доли максимальной команды."]
    building = Building()
    torch.set_num_threads(1)
    records = []
    try:
        for day in days:
            _, pairs["PI", None, day] = episode(building, day, cfg["test_duration_days"], None)
        for seed in seeds:
            cp = torch.load(folder / "checkpoints" / f"resume-KAN-{seed}.pt", map_location="cpu", weights_only=True)
            if cp["config"] != cfg or cp["episode"] != cfg["episode_budget"]:
                raise ValueError(f"Incomplete or mismatched run for seed {seed}")
            policy = Policy("KAN")
            policy.load_state_dict(cp["best"]["policy"])
            weights, quality, visits = extract_rule(building, policy)
            def rule(state):
                return float((1 + np.tanh(design(state[None])[0] @ weights)) / 2)
            plot_edges(policy, weights, visits, folder / f"edges-{seed}.png")
            exact = exact_spline_weights(policy)
            grid = np.array(np.meshgrid(*([np.linspace(-1, 1, 9)] * len(FEATURES)))).reshape(4, -1).T
            with torch.no_grad():
                logits = policy.actor(torch.tensor(grid, dtype=torch.float32)).numpy()
            np.testing.assert_allclose(design(grid) @ exact, logits, rtol=2e-6, atol=2e-6)
            formulas += ["", f"## Seed {seed}", "", "Упрощённое правило", "", f"`u = {expression(weights)}`", "",
                         f"Выбраны веса на эпизоде {cp['best']['episode']}. Слагаемых помимо константы — {quality['terms']}. "
                         f"Валидационная RMSE команды равна {quality['rmse']:.4f}, максимальная ошибка — "
                         f"{quality['max_error']:.4f}. [Функции на связях](edges-{seed}.png)", "",
                         "| Предыдущая команда | Комната 19 °C | 21 °C | 23 °C |",
                         "| ---: | ---: | ---: | ---: |"]
            for previous in (0.25, 0.75):
                actions = [rule(np.array([(21-temp)/3, 0, 2*previous-1, 1])) for temp in (19, 21, 23)]
                formulas.append(f"| {previous:.2f} | " + " | ".join(f"{u:.3f}" for u in actions) + " |")
            formulas += ["", "Полное выражение политики", "", f"`u = {expression(exact)}`"]
            for day in days:
                _, metrics = episode(building, day, cfg["test_duration_days"], rule)
                pairs["Формула", seed, day] = metrics
                records.append(dict(seed=seed, day=day, **metrics))
    finally:
        building.close()
    write_csv(folder / "formula-test.csv", records)
    (folder / "formulas.md").write_text("\n".join(formulas) + "\n")

    sections = ["## Архитектура политики и цена её упрощения", "",
                "На одних и тех же тестовых неделях сравниваются встроенный PI, исходная KAN, извлечённая формула "
                "и MLP как контрольная архитектура. Для KAN и MLP совпадают алгоритм PPO, доступные признаки, "
                "бюджет и процедура выбора весов. Результаты MLP на этих неделях были известны до эксперимента. "
                "Настройки KAN и процедура упрощения взяты из пилота. Веса и формулы выбирались без тестовых недель.",
                "", "| Контроллер | Энергия, кВт·ч/неделю | Дискомфорт, °C·ч/неделю | Изменения команды | J |",
                "| --- | ---: | ---: | ---: | ---: |"]
    for name in ("KAN", "Формула", "MLP", "PI"):
        selected = [metrics for (label, _, _), metrics in pairs.items() if label == name]
        sections.append(f"| {name} | " + " | ".join(f"{mean(m[k] for m in selected):.2f}" for k in METRICS) + " |")
    for candidate, baseline, required in (("KAN", "MLP", cfg["kan_vs_mlp_required_pairs"]),
                                          ("Формула", "KAN", cfg["formula_vs_kan_required_pairs"])):
        sections += ["", f"### {candidate} относительно {baseline}", "",
                     "| Seed | День | Δ энергии, % | Δ дискомфорта, °C·ч/сутки | В допуске |",
                     "| ---: | ---: | ---: | ---: | --- |"]
        passed = 0
        for seed in seeds:
            for day in days:
                ref = pairs[baseline, seed, day]
                target = pairs[candidate, seed, day]
                de = target["energy_kwh"] / ref["energy_kwh"] - 1
                dd = (target["discomfort_kh"] - ref["discomfort_kh"]) / cfg["test_duration_days"]
                ok = de <= cfg["energy_margin_fraction"] and dd <= cfg["daily_discomfort_margin_kh"]
                passed += ok
                sections.append(f"| {seed} | {day} | {100*de:+.2f} | {dd:+.2f} | {'да' if ok else 'нет'} |")
        sections += ["", f"В границы +5% энергии и +0,5 °C·ч/сутки дискомфорта уложились {passed} "
                     f"из {len(seeds)*len(days)} пар. Заранее заданный порог — {required}."]
    sections += ["", "[Символьные выражения, графики связей и реакция на температуру](formulas.md)", "",
                 f"Команда для воспроизведения извлечения формул, сравнения и полного отчёта после "
                 f"обучения — `bash heating/run.sh heating.long_kan_rules {folder}`. "
                 "Для сопоставления требуются локальные результаты недельной оценки "
                 f"[контрольной MLP](../{cfg['mlp_control']}/summary.md)."]
    report(folder)
    with (folder / "summary.md").open("a") as stream:
        stream.write("\n" + "\n".join(sections) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    interpret(parser.parse_args().folder)
