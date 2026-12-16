"""Compare terminal policies with validation-selected policies at the two PPO budgets."""
import argparse
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .architecture_report import draw_curve, markdown_table
from .architecture_study import config, load
from .paired_rl import files
from .paired_rl_report import means, numbers, read, within


def training_plot(folder):
    """Draw the observed checkpoints, including a partial run in progress."""
    cfg = config(folder)
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True, figsize=(13, 8), layout="constrained")
    for ax, name in zip(axes.flat, cfg["actors"], strict=True):
        histories = [load(folder / "checkpoints" / f"{name}-{s}.pt")["history"] for s in cfg["seeds"]]
        draw_curve(ax, histories, cfg["seeds"], cfg["end"])
        ax.axvline(cfg["start"], ls="--", color="0.4", lw=1)
        ax.set_xlim(0, cfg["end"] + cfg["validation_every"])
        ax.set_title(name)
    axes.flat[0].legend()
    fig.supxlabel("Завершённые эпизоды PPO")
    fig.supylabel("Средний штраф J за 48 часов на двух валидационных периодах")
    fig.savefig(folder / "training.png", dpi=150)
    plt.close(fig)


def report(folder):
    cfg = config(folder)
    source = folder.parent / cfg["source"]
    group = cfg["test_group"]
    days = config(source)["tests"][group]
    seeds = cfg["seeds"]
    start, end = cfg["start"], cfg["end"]
    scores, weather = {}, {}
    validation, tests, comparisons, rules, expressions = [], [], [], [], []
    for name in cfg["actors"]:
        labels = ["last", "best"] + ([] if name == "MLP" else ["formula"])
        for seed in seeds:
            history = [dict(episode=int(r["episode"]), validation_penalty=float(r["validation_penalty"]))
                       for r in read(folder / f"validation-{name}-{seed}.csv")]
            if [r["episode"] for r in history] != list(range(cfg["validation_every"], end+1, cfg["validation_every"])):
                raise ValueError(f"Incomplete history for {name}, {seed}")
            y = numbers(history, "validation_penalty")
            directory, _ = files(source, name, seed)
            old_y = numbers(read(directory / f"validation-{name}-{seed}.csv"), "validation_penalty").astype(float)
            np.testing.assert_array_equal(y[:len(old_y)], old_y)
            if not np.isfinite(y).all():
                raise ValueError(f"Nonfinite validation for {name}, {seed}")
            best = min(history, key=lambda r: r["validation_penalty"])
            at_start = next(r["validation_penalty"] for r in history if r["episode"] == start)
            validation.append([name, seed, f"{at_start:.2f}", f"{y[-1]:.2f}", best["episode"],
                               f"{best['validation_penalty']:.2f}", f"{y[-1]-best['validation_penalty']:.2f}",
                               f"{y[-32:-16].mean():.2f}", f"{y[-16:].mean():.2f}"])
            old = {int(r["day"]): r for r in read(source / f"test-{name}-{start}-{seed}.csv")
                   if r["controller"] == name and r["group"] == group}
            actual = set()
            for r in read(folder / f"test-{name}-{seed}.csv"):
                b, label, day = int(r["budget"]), r["controller"], int(r["day"])
                key = (name, b, label, seed, day)
                if key in scores or int(r["seed"]) != seed or r["group"] != group:
                    raise ValueError(f"Unexpected test row {key}")
                if weather.setdefault(day, r["weather"]) != r["weather"] or r["weather"] != old[day]["weather"]:
                    raise ValueError(f"Changed test weather on day {day}")
                measurement = {k:float(r[k]) for k in ("penalty", "energy_kwh", "discomfort_kh")}
                if not np.isfinite(list(measurement.values())).all():
                    raise ValueError(f"Nonfinite test metrics {key}")
                if b == start and label == "best":
                    np.testing.assert_allclose(list(measurement.values()), [float(old[day][k]) for k in measurement],
                                               rtol=1e-6, atol=1e-6)
                scores[key] = measurement
                actual.add((b, label, day))
            expected = {(b, l, d) for b in (start, end) for l in labels for d in days if b == end or l != "formula"}
            if actual != expected:
                raise ValueError(f"Missing test measurements for {name}, {seed}")
            if name != "MLP":
                detail = json.loads((folder / f"formula-{name}-{seed}.json").read_text())
                if detail["episode"] != best["episode"] or not 0 <= detail["export_max"] <= 1e-4:
                    raise ValueError(f"Invalid expression for {name}, seed {seed}")
                expressions.extend([f"## {name}, сид {seed}", f"Выбран эпизод {best['episode']}. "
                                    f"RMSE относительно численной политики {detail['action_rmse']:.5f}. "
                                    f"Максимальная ошибка экспорта символьной сети {detail['export_max']:.2g}.",
                                    "```text\nu = " + detail["expression"] + "\n```"])
        def measurements(budget, label):
            return [scores[name, budget, label, s, d] for s in seeds for d in days]
        for b in (start, end):
            for label in ("last", "best"):
                tests.append([name, b, "последняя" if label == "last" else "по валидации",
                              *means(measurements(b, label))])
        before, after = [numbers(measurements(b, "last"), "penalty") for b in (start, end)]
        comparisons.append([name, f"{before.mean():.2f}", f"{after.mean():.2f}",
                            f"{(after.mean()/before.mean()-1)*100:+.1f}%", f"{sum(after <= .95*before)}/9"])
        if name != "MLP":
            actor, rule = measurements(end, "best"), measurements(end, "formula")
            rules.append([name, means(actor)[0], *means(rule), f"{within(rule, actor, 7).sum()}/9"])
    training_plot(folder)
    sections = ["# Продление обучения pykan и MLP до 1000 эпизодов",
                "## Политика в конце обучения",
                "Средние недельные штрафы на днях 25, 80 и 335 одного здания BOPTEST. Меньшее значение лучше. "
                "Гипотеза для каждой архитектуры требует снижения штрафа минимум на 5% в шести из девяти пар "
                "«сид × неделя». Для этого сравнения взяты веса ровно на указанных эпизодах.",
                markdown_table(["Актор", "J на 256", "J на 1000", "Изменение среднего", "Пар со снижением ≥5%"], comparisons),
                "## Кривые обучения и выбор снимка",
                "Каждая точка — проверка детерминированной политики на одних и тех же двух периодах по 48 часов. "
                "Вертикальная линия показывает начало продолжения на эпизоде 256. Последние два столбца — "
                "средние за две соседние группы по 16 проверок. По ним видно, сохранялось ли ухудшение или "
                "улучшение в конце прогона.",
                "![Кривые по всем сидам до 1000 эпизодов](training.png)",
                markdown_table(["Актор", "Сид", "J на 256", "J на 1000", "Эпизод минимума",
                                "Минимум J", "J на 1000 минус минимум", "Средний J, 752–872", "Средний J, 880–1000"], validation),
                "## Электричество, комфорт и выбор политики",
                "Отбор снимка по валидации использует минимум J на всех проверках до соответствующего бюджета. "
                "Каждая строка — среднее девяти недельных прогонов данной политики.",
                markdown_table(["Актор", "Бюджет", "Политика", "J", "кВт·ч", "°C·ч"], tests),
                "## Прямой символьный экспорт",
                "Формулы получены с помощью auto_symbolic() и symbolic_formula() из снимков, выбранных по валидации. "
                "Каждое выражение самостоятельно управляло насосом на тех же неделях. Для замены актора требовалось "
                "сохранить расход электричества в пределах +5% и дискомфорт в пределах +3,5 °C·ч за неделю в 9/9 пар.",
                markdown_table(["Актор", "J актора", "J формулы", "кВт·ч формулы", "°C·ч формулы", "Пар в допусках"], rules),
                "[Девять формул по архитектурам и сидам](formulas.md)",
                "## Воспроизведение",
                "Продолжены последние состояния на эпизоде 256 с исходными весами актора и критика, состоянием Adam "
                "и генераторов погоды и действий. Источник обновлений PPO — награда симулятора. "
                "По 744 новых эпизода на запуск. Один эпизод — 48 часов с решением каждые 15 минут. "
                "Штраф J = электроэнергия + 5 × дискомфорт + 0,03 × сумма изменений команды. "
                "Тестовые недели использовались в предыдущем исследовании. "
                f"[Протокол и восстановление исходных снимков](../{source.name}/summary.md).",
                f"```bash\nconda activate tatneft\nstudy={folder}\nbash heating/run.sh heating.budget_study \"$study\"\n"
                "bash heating/run.sh heating.budget_report \"$study\"\n```"]
    (folder / "summary.md").write_text("\n\n".join(sections)+"\n")
    definitions = ("u — доля мощности насоса. Входы ограничены диапазоном [−1, 1]. "
                   "x₁=(21−Tкомн)/3, x₂=(Tнар−3)/12, x₃=2uпред−1, x₄=(Tниж−18)/3.")
    (folder / "formulas.md").write_text("\n\n".join(["# Формулы после 1000 эпизодов", definitions, *expressions])+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--training-only", action="store_true", help="Plot the checkpoints available so far.")
    args = parser.parse_args()
    if args.training_only:
        training_plot(args.folder)
    else:
        report(args.folder)
