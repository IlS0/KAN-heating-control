"""Report measured learning histories and paired weather outcomes at two budgets."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from .learning_curves import plot


def read_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def report(folder):
    cfg = json.loads((folder / "config.json").read_text())
    short, long = cfg["reference_budget"], cfg["episode_budget"]
    every = cfg["validation_every"]
    source = folder.parent / cfg["source"]
    original = json.loads((source / "config.json").read_text())
    actor = cfg["architecture"]
    summaries = [f"# Продление обучения {actor}-PPO", "",
                 f"Бюджет увеличен с {short} до {long} эпизодов на каждый seed. "
                 f"Число шагов в эпизоде — {original['steps']}. После каждых {every} эпизодов "
                 "детерминированная политика проходит два фиксированных валидационных эпизода. "
                 "График показывает средний штраф J, меньшие значения лучше. Кольцо отмечает минимум. "
                 "Условием завершения был бюджет взаимодействий со средой.", "",
                 "## Динамика валидации", "",
                 "| Seed | J на 32 | Лучший J до 32 | Лучший J до 256 | Эпизод минимума | J на 256 |",
                 "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    weeks = cfg["test_start_days"]
    all_tests = []
    histories = []
    for seed in cfg["seeds"]:
        history = {int(r["episode"]): float(r["validation_penalty"])
                   for r in read_rows(folder / f"validation-{actor}-{seed}.csv")}
        assert list(history) == list(range(every, long+1, every))
        histories.append(history)
        best_short = min((n for n in history if n <= short), key=history.get)
        best_long = min(history, key=history.get)
        summaries.append(f"| {seed} | {history[short]:.2f} | {history[best_short]:.2f} | "
                         f"{history[best_long]:.2f} | {best_long} | {history[long]:.2f} |")
        tests = read_rows(folder / f"test-{seed}.csv")
        expected = {(b, day) for b in ("pilot", "extended") for day in weeks}
        assert len(tests) == len(expected) and {(r["budget"], int(r["day"])) for r in tests} == expected
        for r in tests:
            assert int(r["seed"]) == seed
            assert int(r["selected_episode"]) == (best_short if r["budget"] == "pilot" else best_long)
        all_tests.extend(tests)
    plot(folder)
    summaries += ["", "[График всех замеров](learning-curves.png)", "",
                  "Последние четыре последовательных замера, средние по трём seed:", ""]
    for n in range(long - 3*every, long+1, every):
        summaries.append(f"- Эпизод {n} — {mean(h[n] for h in histories):.2f}.")
    summaries += ["", "## Перенос выбранных политик", "",
                  "Для каждого бюджета взяты веса с наименьшим штрафом на валидации. Проверка проведена "
                  f"на трёх отложенных семидневных периодах со стартом в дни {', '.join(map(str,weeks))}. "
                  "Начало и суточный прогрев под PI совпадают для всех контроллеров. "
                  "J = энергия + 5 × дискомфорт + 0,03 × сумма изменений команды.", "",
                  "| Бюджет, эпизоды | Энергия, кВт·ч/неделю | Дискомфорт, °C·ч/неделю | J |",
                  "| --- | ---: | ---: | ---: |"]
    for budget, label in (("pilot", short), ("extended", long)):
        selected = [r for r in all_tests if r["budget"] == budget]
        vals = [mean(float(r[key]) for r in selected) for key in ("energy_kwh", "discomfort_kh", "penalty")]
        summaries.append(f"| {label} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
    summaries += ["", "| Seed | Начальный день | J до продления | J после продления |",
                  "| ---: | ---: | ---: | ---: |"]
    better = 0
    for seed in cfg["seeds"]:
        for day in weeks:
            pair = {r["budget"]: float(r["penalty"]) for r in all_tests
                    if int(r["day"]) == day and int(r["seed"]) == seed}
            better += pair["extended"] < pair["pilot"]
            summaries.append(f"| {seed} | {day} | {pair['pilot']:.2f} | {pair['extended']:.2f} |")
    summaries += ["", f"Штраф уменьшился в {better} из 9 пар. Все периоды взяты из одного погодного года "
                  "для одного здания. Минимум валидационной кривой и последний замер относятся к разным "
                  "версиям весов, если минимум был достигнут раньше.", "",
                  "## Воспроизведение", "",
                  f"Из корня проекта в окружении tatneft для каждого seed из конфигурации запускается "
                  f"`bash heating/run.sh heating.long_training {folder} --seed SEED`, "
                  f"затем `bash heating/run.sh heating.long_report {folder}`. Используются модель, "
                  "параметры PPO и CPU-режим исходного пилота. При каждом замере локально сохраняются "
                  "параметры актора и критика, состояние Adam и обоих генераторов случайных чисел. "
                  "Повторный запуск в этой папке продолжает расчёт с последнего сохранённого замера."]
    (folder / "summary.md").write_text("\n".join(summaries) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
