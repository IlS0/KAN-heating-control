"""Generate curves, weekly comparisons and executable spline descriptions."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .architecture_rules import commands, complexity
from .architecture_study import archive, config, finalists, load, ranking, REFERENCE

COLORS = ("#2363a3", "#bf572d", "#247746")


def title(name):
    if name.startswith(("pykan_", "efficient-kan_")):
        library, shape, grid = name.split("_")
        return f"{library}\n{shape.replace('-', '–')} · {grid}"
    if "_k" not in name:
        return name
    shape, knots = name.split("_k")
    return f"{shape.replace('-', '–')} · {knots} узл."


def history(folder, name, seed):
    return load(archive(folder, name, seed))["history"]


def draw_curve(axis, histories, seeds, limit):
    for seed, rows, color in zip(seeds, histories, COLORS):
        selected = [r for r in rows if r["episode"] <= limit]
        axis.plot([r["episode"] for r in selected], [r["validation_penalty"] for r in selected],
                  ".-", lw=1.4, ms=4, color=color, label=f"seed {seed}")
    axis.grid(alpha=.22)


def curves(folder, study, names, limit, filename, columns):
    rows = (len(names) + columns - 1) // columns
    fig, grid = plt.subplots(rows, columns, squeeze=False, figsize=(4.3*columns, 2.45*rows+0.9),
                             sharex=True, sharey=True, layout="constrained")
    for axis, name in zip(grid.flat, names):
        data = [history(folder, name, seed) for seed in study["seeds"]]
        draw_curve(axis, data, study["seeds"], limit)
        axis.set_title(title(name))
    grid.flat[0].legend(fontsize=8)
    fig.supxlabel("Завершённые эпизоды PPO")
    fig.supylabel("Штраф J за 48 ч на валидации")
    fig.savefig(filename, dpi=145)
    plt.close(fig)


def markdown_table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [headers, ["---"]*len(headers), *rows])


def response_plot(arm_dir, fits, exact_fn=commands, compact_fn=commands):
    fig, grid = plt.subplots(2, 2, figsize=(8.6, 6), sharey=True, layout="constrained")
    slices = [(np.linspace(18, 24), "Температура комнаты, °C"),
              (np.linspace(-9, 15), "Температура снаружи, °C"),
              (np.linspace(0, 1), "Предыдущая команда"),
              (np.linspace(15, 21), "Нижняя уставка, °C")]
    for i, (axis, (physical, label)) in enumerate(zip(grid.flat, slices)):
        states = np.tile([0., 0., -.5, 1.], (len(physical), 1))
        states[:, i] = np.linspace(1, -1, len(physical)) if i == 0 else np.linspace(-1, 1, len(physical))
        for color, (seed, fit) in zip(COLORS, fits.items()):
            axis.plot(physical, exact_fn(fit["exact"], states), color=color, label=f"seed {seed}")
            axis.plot(physical, compact_fn(fit["rule"], states), "--", color=color, lw=1.2)
        axis.set(xlabel=label, ylim=(-.015, 1.015))
        axis.grid(alpha=.22)
    grid[0, 0].legend(fontsize=8)
    fig.supylabel("Команда насосу, доля максимума")
    fig.savefig(arm_dir / "responses.png", dpi=150)
    plt.close(fig)


def hinge_expression(node):
    """Convert each reduced edge on [-1, 1] to an affine term plus slope changes."""
    bias = node["bias"]
    terms = []
    for i, points in node["edges"].items():
        grid, values = np.asarray(points).T
        slopes = np.diff(values) / np.diff(grid)
        bias += values[0] - slopes[0] * grid[0]
        terms.append((slopes[0], f"x{i}"))
        for knot, delta in zip(grid[1:-1], np.diff(slopes)):
            terms.append((delta, f"max(0, x{i} − ({knot:g}))"))
    return f"{bias:.8g}" + "".join(f" {'+' if c >= 0 else '−'} {abs(c):.8g}·{term}"
                                  for c, term in terms if c != 0)


def rules_file(arm_dir, seeds):
    sections = ["# Правила управления тепловым насосом",
                "Входы ограничены диапазоном [−1, 1]. "
                "x₁ = (21 − Tкомн)/3, x₂ = (Tнар − 3)/12, x₃ = 2uпред − 1, x₄ = (Tниж − 18)/3. "
                "Температуры в °C, u — доля мощности. Каждый узел вычисляет "
                "hⱼ = tanh(bⱼ + Σᵢ fᵢⱼ(hᵢ)). На первом слое hᵢ = xᵢ. Итоговая команда u = (1 + h₁ последнего слоя)/2.",
                "Каждая строка задаёт один узел. Пары (вход, значение) задают функцию ребра линейной интерполяцией. "
                "Индекс ребра указывает номер входа с предыдущего слоя, нумерация с 1. "
                "Постоянные вклады упрощённых рёбер включены в смещение b. Числа округлены до 10 значащих цифр."]
    metrics = {}
    for seed in seeds:
        fit = json.loads((arm_dir / f"rules-{seed}.json").read_text())
        metrics[seed] = fit
        sections += [f"## Seed {seed}",
                     f"Допуск на ребро {fit['tolerance']:g}. На 384 валидационных состояниях "
                     f"RMSE команды {fit['rmse']:.5f}, максимальная ошибка {fit['maximum']:.5f}."]
        for label, key in [("Исходная формула", "exact"), ("Упрощённая формула", "rule")]:
            layers = fit[key]
            edges, knots = complexity(layers)
            sections.append(f"### {label} · рёбер {edges}, узлов интерполяции {knots}")
            if key == "rule" and len(layers) == 1:
                sections.append("Прямая запись для четырёх нормализованных входов\n\n"
                                + "```text\nz = " + hinge_expression(layers[0][0])
                                + "\nu = (1 + tanh(z))/2\n```")
            for layer, nodes in enumerate(layers, 1):
                for j, node in enumerate(nodes, 1):
                    lines = [f"слой {layer}, узел {j}, b = {node['bias']:.10g}"]
                    for i, points in node["edges"].items():
                        coords = " ".join(f"({x:g}, {y:.10g})" for x, y in points)
                        lines.append(f"вход {i}: {coords}")
                    sections.append("```text\n" + "\n".join(lines) + "\n```")
    response_plot(arm_dir, metrics)
    sections += ["## Отклик управления",
                 "На каждом графике меняется один вход. Остальные фиксированы на 21 °C в комнате, "
                 "3 °C снаружи, предыдущей команде 25% и нижней уставке 21 °C. "
                 "Сплошные линии — исходная KAN, пунктирные — упрощённые правила. "
                 "Сечения показывают значения функции, включая входы вне посещённых состояний.",
                 "![Сечения управляющей функции](responses.png)"]
    (arm_dir / "formulas.md").write_text("\n\n".join(sections) + "\n")
    return metrics


def test_plot(folder, names, records, seeds, days):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for ax, metric, ylabel in zip(axes, ["energy_kwh", "discomfort_kh"],
                                  ["Электроэнергия, кВт·ч за неделю", "Дискомфорт, °C·ч за неделю"]):
        for i, day in enumerate(days):
            for j, seed in enumerate(seeds):
                vals = [records[(n, 0 if n == "PI" else seed, day)][metric] for n in names]
                ax.plot(range(len(names)), vals, ".-", lw=.75, color=COLORS[i], alpha=.65,
                        label=f"День {day}" if j == 0 else None)
        ax.set_xticks(range(len(names)), [title(n).replace(" · ", "\n") for n in names], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.22)
    axes[0].legend(fontsize=8)
    fig.savefig(folder / "test-weeks.png", dpi=150)
    plt.close(fig)


def report(folder):
    study = config(folder)
    selected, seeds, days = finalists(folder), study["seeds"], study["test_start_days"]
    names = list(study["variants"])
    curves(folder, study, names, study["screen_episodes"], folder / "screen.png", 3)
    curves(folder, study, selected, study["final_episodes"], folder / "finalists.png", 3)
    with (folder / "weekly.csv").open() as stream:
        records = {(r["controller"], int(r["seed"]), int(r["day"])):
                   {k: float(r[k]) for k in ("penalty", "energy_kwh", "discomfort_kh", "variation",
                                             "underheating_kh", "overheating_kh")}
                   for r in csv.DictReader(stream)}
    if len(records) != (len(selected)*2+1)*len(seeds)*len(days)+len(days):
        raise ValueError("Unexpected weekly evaluation coverage")
    keys = [(s, d) for s in seeds for d in days]

    def values(n, metric):
        return np.array([records[n, 0 if n == "PI" else s, d][metric] for s, d in keys])

    def wins(n):
        return int(np.sum((values(n, "penalty") <= .9*values(REFERENCE, "penalty")) &
                          (values(n, "energy_kwh") <= 1.05*values(REFERENCE, "energy_kwh"))))

    def fidelity(n):
        return int(np.sum((values(n+"_rule", "energy_kwh") <= 1.05*values(n, "energy_kwh")) &
                          (values(n+"_rule", "discomfort_kh") - values(n, "discomfort_kh")
                           <= study["test_duration_days"]*.5)))

    def means(n):
        return [f"{values(n, k).mean():.2f}" for k in ("penalty", "energy_kwh", "discomfort_kh")]

    run = f"bash heating/run.sh heating.architecture_study {folder}"
    test = f"bash heating/run.sh heating.architecture_test {folder}"
    charts = f"bash heating/run.sh heating.architecture_report {folder}"
    description = ["# Архитектура KAN для управления отоплением",
                   "12 архитектур × 3 сида. Четыре нормализованных входа, одна команда тепловому насосу. "
                   "Числа между 4 и 1 обозначают ширину скрытых слоёв. На каждом ребре обучается кусочно-линейная функция "
                   "с 3, 5 или 9 равноотстоящими узлами. В скрытых узлах используется tanh суммы входящих функций со смещением.",
                   "Проверяем три вопроса. Как при фиксированном бюджете меняется штраф с шириной, глубиной "
                   "и числом узлов интерполяции? Сохраняет ли преимущество выбранная архитектура на новых неделях? "
                   "Сохраняет ли упрощённая формула комфорт и расход энергии при замкнутом управлении?",
                   "Во всех запусках одинаковые PPO, критик 4–32–1, награда, дни погоды и начальная команда. "
                   "Сравнения между архитектурами парные по сиду и погоде. В многослойных сетях начальные скрытые "
                   "рёбра линейные со случайным наклоном, начальные выходные рёбра нулевые. "
                   "Один эпизод — 48 часов, 192 действия. Каждые восемь эпизодов политика без шума проходит два "
                   "валидационных отрезка. J = энергия в кВт·ч + 5 × дискомфорт в °C·ч + 0,03 × сумма изменений команды.",
                   "## Отбор при бюджете 64 эпизода",
                   "Для каждого сида взят минимальный средний штраф на двух валидационных отрезках. "
                   "Последняя колонка — среднее этих минимумов. Меньше лучше. Для финала взяты две лучшие "
                   "альтернативы и исходная 4–1 с пятью узлами. История и веса исходной политики взяты из предыдущего "
                   "эксперимента при идентичном протоколе. Бюджеты фиксированы, сходимость не проверялась."]
    rows = []
    formula_rows = []
    for score, params, n, scores in ranking(folder):
        arm_dir = folder.parent / study["variants"][n]
        link = f"[{title(n)}](../{arm_dir.name}/summary.md)"
        rows.append([link, params, *[f"{a:.2f}" for a in scores], f"{score:.2f}"])
        budget = study["final_episodes"] if n in selected else study["screen_episodes"]
        curves(folder, study, [n], budget, arm_dir / "training.png", 1)
        arm_sections = [f"# KAN {title(n)}", f"Обучаемых параметров актора {params}. "
                        f"Бюджет на сид {budget} эпизодов. На первых 64 эпизодах минимальный валидационный J "
                        f"по сидам 11, 23, 47 составил {', '.join(f'{v:.2f}' for v in scores)}. Среднее {score:.2f}.",
                        f"[График обучения](training.png) · [Протокол и воспроизведение](../{folder.name}/summary.md)."]
        if n in selected:
            arm_sections.append(f"Недельный тест, среднее по 9 парам. J, энергия (кВт·ч) и дискомфорт (°C·ч) "
                                f"составили {', '.join(means(n))} соответственно. "
                                f"Упрощённая формула выдержала допуски в {fidelity(n)}/9 парах. [Формулы](formulas.md).")
            fits = rules_file(arm_dir, seeds)
            for s in seeds:
                fit = fits[s]
                formula_rows.append([title(n), s, complexity(fit["exact"])[1], fit["knots"],
                                     f"{fit['rmse']:.4f}", f"{fit['maximum']:.4f}"])
        else:
            arm_sections.append("По заранее заданному правилу отбора этот вариант завершил исследование после 64 эпизодов.")
        (arm_dir / "summary.md").write_text("\n\n".join(arm_sections) + "\n")
    description += [markdown_table(["KAN", "Параметры актора", *seeds, "Средний J"], rows),
                    "![Валидация всех архитектур за 64 эпизода](screen.png)",
                    "## Финал при бюджете 256 эпизодов",
                    "Для трёх сидов каждой архитектуры выбран собственный чекпоинт по минимуму валидационного штрафа.",
                    markdown_table(["KAN", "Эпизоды выбранных чекпоинтов (11, 23, 47)", "Валидационный J (11, 23, 47)"],
                                   [[title(n), ", ".join(str(b["episode"]) for b in best),
                                     ", ".join(f"{b['score']:.2f}" for b in best)] for n in selected
                                    for best in [[load(archive(folder, n, s))["best"] for s in seeds]]]),
                    "![Валидация финалистов за 256 эпизодов](finalists.png)",
                    "## Недельный тест", "Стартовые дни 25, 80 и 335 одного погодного года BOPTEST. "
                    "Перед каждой неделей — одинаковый суточный прогрев на PI. Отбор архитектуры, чекпоинта "
                    "и формулы завершён на валидации. Средние для обученных политик охватывают 9 пар, "
                    "для детерминированного встроенного PI — 3 недели. MLP обучена тем же PPO до 256 эпизодов."]
    plain = [*selected, "MLP", "PI"]
    weekly_rows = []
    for label, n in [(title(n), n) for n in plain] + [(title(n)+" (формула)", n+"_rule") for n in selected]:
        weekly_rows.append([label, *means(n), f"{values(n, 'underheating_kh').mean():.2f}",
                            f"{values(n, 'overheating_kh').mean():.2f}"])
    description.append(markdown_table(["Политика", "J / нед.", "кВт·ч / нед.", "Дискомфорт, °C·ч",
                                       "Ниже уставки, °C·ч", "Выше уставки, °C·ч"], weekly_rows))
    test_plot(folder, plain, records, seeds, days)
    description += ["![Парные недельные показатели](test-weeks.png)",
                    "Условие успеха новой архитектуры — уменьшение J минимум на 10% при росте энергии максимум на 5% "
                    "относительно исходной KAN в 6 из 9 пар. Для формулы допустим рост энергии до 5% и "
                    "дискомфорта до 0,5 °C·ч за сутки относительно собственной политики во всех 9 парах.",
                    markdown_table(["KAN", "Успех против исходной", "Формула в допусках"], [
                        [title(n), "База" if n == REFERENCE else f"{wins(n)}/9", f"{fidelity(n)}/9"] for n in selected]),
                    "## Выводы"]
    for n in selected[1:]:
        rel = 100*(values(n, "penalty").mean()/values(REFERENCE, "penalty").mean()-1)
        verdict = "выполнен" if wins(n) >= 6 else "не выполнен"
        description.append(f"{title(n)}: изменение среднего недельного штрафа относительно исходной KAN {rel:+.1f}%. "
                           f"Парный критерий улучшения {verdict} ({wins(n)}/9).")
    description += ["Ранжирование относится к указанному бюджету отбора. Девять пар повторно используют три недели "
                    "и три сида одного здания. Для девяти отсеянных вариантов недельное качество при 256 эпизодах неизвестно.",
                    "## Интерпретируемость",
                    "Полная формула каждого финалиста воспроизводит детерминированную команду с абсолютной ошибкой "
                    "до 0,000001 на валидационных состояниях и 4096 псевдослучайных входах. Для упрощённой версии "
                    "постоянные рёбра складываются со смещением, а промежуточные точки удаляются до заданного допуска. "
                    "Из вариантов с RMSE ≤ 0,025 и максимальной ошибкой ≤ 0,1 на валидационных состояниях взят вариант "
                    "с наименьшим числом точек. Недельные результаты выше измерены при управлении самим правилом.",
                    markdown_table(["KAN", "Seed", "Точек до", "Точек после", "RMSE команды", "Макс. ошибка"], formula_rows),
                    "## Парные результаты", "Для каждой пары приведены недельные J и изменения расхода электричества "
                    "относительно исходной KAN.",
                    markdown_table(["Seed", "День", *[f"J {title(n)}" for n in selected],
                                    *[f"Δ энергии {title(n)}, %" for n in selected[1:]]], [
                        [s, d, *[f"{records[n,s,d]['penalty']:.2f}" for n in selected],
                         *[f"{100*(records[n,s,d]['energy_kwh']/records[REFERENCE,s,d]['energy_kwh']-1):+.2f}"
                           for n in selected[1:]]] for s, d in keys]),
                    "## Воспроизведение", "Из корня репозитория в conda tatneft с PyTorch, NumPy, Matplotlib, "
                    "FMPy и FMU BOPTEST. Хеш FMU и параметры PPO указаны в [конфигурации исходного обучения]"
                    f"(../{study['source']}/config.json). Для чистого запуска сначала воспроизведите сохранённые "
                    "контрольные обучения KAN и MLP, по три сида каждого.",
                    "```bash\nfor seed in 11 23 47; do\n"
                    f'    bash heating/run.sh heating.long_training experiments/{study["reference_run"]} --seed "$seed"\n'
                    f'    bash heating/run.sh heating.long_training experiments/{study["mlp_control"]} --seed "$seed"\n'
                    "done\n" + "\n".join([run, test, charts]) + "\n```"]
    (folder / "summary.md").write_text("\n\n".join(description) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
