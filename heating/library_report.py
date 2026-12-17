"""Publish paired library benchmarks, learning curves and reproducible controller formulas."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .architecture_report import curves, markdown_table, response_plot, test_plot
from .architecture_study import archive, config, finalists, load, ranking
from .library_rules import exact_command, poly_command

BASELINE = "4-1_k3"


def polynomial_text(rule):
    terms = []
    for c, powers in zip(rule["coef"], rule["powers"]):
        factors = [f"x{i}" if p == 1 else f"x{i}^{p}" for i, p in enumerate(powers, 1) if p]
        terms.append(f"{c:+.10g}" + "".join("*"+f for f in factors))
    return " ".join(terms)


def formulas(arm_dir, seeds):
    sections = ["# Формулы команды тепловому насосу",
                "Входы x1=(21−Tкомн)/3, x2=(Tнар−3)/12, x3=2uпред−1, x4=(Tниж−18)/3 ограничены "
                "интервалом [−1,1]. Температуры в °C. Каждые 15 минут политика задаёт u=(1+tanh(z))/2.",
                "В точном выражении выход узла — сумма функций входящих рёбер. Для каждой строки "
                "f(t) = a·SiLU(t) + Σₘ cₘ Bₘ,₃(t), где SiLU(t)=t/(1+exp(−t)), а Bₘ,₃ — базисный "
                "кубический B-сплайн с опорой от узла m до m+4 приведённой расширенной сетки. "
                "На выходе сети к сумме прибавляется b. Это выражение проверено отдельно реализацией SciPy. "
                "Сокращённая формула напрямую аппроксимирует z полиномом нормализованных наблюдений."]
    fits = {}
    examples = []
    for seed in seeds:
        fit = json.loads((arm_dir / f"rules-{seed}.json").read_text())
        rule, exact = fit["compact"], fit["exact"]
        fits[seed] = dict(exact=exact, rule=rule)
        states = np.array([[x, 0., -.5, 1.] for x in [2/3, 0., -2/3]])
        examples.append([seed, *[f"{100*u:.1f}%" for u in exact_command(exact, states)]])
        sections += [f"## Seed {seed}", f"Упрощённое выражение степени {rule['degree']}. Валидационные RMSE "
                     f"{rule['rmse']:.5f} и максимальная ошибка {rule['maximum']:.5f} в долях команды. "
                     f"Допуски по команде {'выполнены' if rule['feasible'] else 'превышены'}.",
                     "```text\nz = "+polynomial_text(rule)+"\nu = (1 + tanh(z))/2\n```",
                     f"В полном выражении b = {exact['bias']:.10g}. Максимальная ошибка сверки "
                     f"с библиотекой на 384 валидационных и 4096 случайных состояниях составила {fit['exact_max']:.2g}."]
        for l, layer in enumerate(exact["layers"], 1):
            rows = []
            for i, (grid, base, coefficients) in enumerate(zip(layer["grid"], layer["base"], layer["coef"]), 1):
                grid_text = ", ".join(f"{v:.10g}" for v in grid)
                sections.append(f"Слой {l}, вход {i}. Расширенная сетка [{grid_text}].")
                for j, (a, coeff) in enumerate(zip(base, coefficients), 1):
                    rows.append([i, j, f"{a:.10g}", ", ".join(f"{c:.10g}" for c in coeff)])
            sections.append(markdown_table(["Вход", "Выход", "a", "c₀, c₁, …"], rows))
    response_plot(arm_dir, fits, exact_command, poly_command)
    sections += ["## Отклик управления",
                 "Три комнатные температуры при фиксированных условиях. Наружная температура 3 °C, нижняя уставка 21 °C, "
                 "предыдущая команда 25%. В таблице приведена команда исходной библиотечной KAN.",
                 markdown_table(["Seed", "В комнате 19 °C", "В комнате 21 °C", "В комнате 23 °C"], examples),
                 "На рисунке поочерёдно изменён один из четырёх входов. Сплошная линия показывает исходную "
                 "политику, пунктирная — полином. Эти сечения включают также возможные входы вне траекторий обучения.",
                 "![Реакция команды насоса на наблюдения](responses.png)"]
    (arm_dir / "formulas.md").write_text("\n\n".join(sections)+"\n")


def report(folder, screen_only):
    study = config(folder)
    names = list(study["variants"])
    winners = finalists(folder)
    seeds, days = study["seeds"], study["test_start_days"]
    rank = ranking(folder)
    # Adjacent columns show the same topology/grid under the two libraries.
    order = [n for pair in zip(names[:len(names)//2], names[len(names)//2:]) for n in pair]
    curves(folder, study, order, study["screen_episodes"], folder / "screen.png", 2)
    rows = []
    for score, count, name, scores in rank:
        arm = folder.parent / study["variants"][name]
        rows.append([f"[{name}](../{arm.name}/config.json)", count, *[f"{i:.2f}" for i in scores], f"{score:.2f}"])
    sections = ["# Сравнение pykan и efficient-kan в PPO",
                "По шесть архитектур на библиотеку и по три сида (11, 23, 47) на архитектуру. "
                "Числа между 4 и 1 обозначают ширину скрытых слоёв. Обозначение g — число интервалов "
                "фиксированной сетки на [−1,1]. Все B-сплайны кубические, с ветвью SiLU. "
                "Перед обучением выходные ветви обнулены, внешнее обучаемое смещение равно −0,45. "
                "Скрытые слои инициализирует библиотека. Critic 4–32–1 и PPO одинаковы.",
                "В каждом эпизоде 192 команды за 48 часов, валидация каждые 8 эпизодов на отрезках "
                "с дня 40 и 310. Штраф J = кВт·ч + 5 × дискомфорт (°C·ч) + 0,03 × сумма изменений команды.",
                "## Отбор при 64 эпизодах",
                "В таблице для каждого сида приведён минимальный валидационный J при этом бюджете. "
                "Для продолжения выбран один вариант каждой библиотеки по среднему минимуму.",
                markdown_table(["Вариант", "Параметры актора", *seeds, "Средний J"], rows),
                "![Кривые всех библиотечных KAN](screen.png)",
                "Отобраны " + " и ".join(f"`{w}`" for w in winners) + "."]
    if screen_only:
        (folder/"summary.md").write_text("\n\n".join(sections)+"\n")
        return
    with (folder/"weekly.csv").open() as stream:
        metrics = {(r["controller"], int(r["seed"]), int(r["day"])):
                   {k:float(r[k]) for k in ("penalty", "energy_kwh", "discomfort_kh", "underheating_kh", "overheating_kh")}
                   for r in csv.DictReader(stream)}
    if len(metrics) != 57:
        raise ValueError("Missing or repeated weekly evaluations")
    keys = [(s, d) for s in seeds for d in days]

    def values(n, metric):
        return np.array([metrics[n, 0 if n == "PI" else s, d][metric] for s, d in keys])

    curves(folder, study, winners, study["final_episodes"], folder / "finalists.png", 2)
    test_plot(folder, winners+study["comparators"], metrics, seeds, days)
    sections += ["## Финал при 256 эпизодах",
                 markdown_table(["Вариант", "Seed", "Эпизод выбран по валидации", "Валидационный J"], [
                     [name, s, best["episode"], f"{best['score']:.2f}"] for name in winners for s in seeds
                     for best in [load(archive(folder,name,s))["best"]]]),
                 "![Обучение финалистов](finalists.png)",
                 "## Недельные результаты",
                 "Фиксированный тест на днях 25, 80 и 335 одного погодного года BOPTEST. Эти недели уже "
                 "использовались в предыдущей серии. Архитектуры и чекпоинты выбраны по валидации. "
                 "Сравнение с прежней KAN и MLP парное по сиду и погоде. Для PI усреднены три недели.",
                 markdown_table(["Вариант", "J / неделю", "кВт·ч / неделю", "°C·ч / неделю", "Недогрев, °C·ч",
                                 "Перегрев, °C·ч"], [[n, *[f"{values(n,m).mean():.2f}" for m in
                                  ("penalty", "energy_kwh", "discomfort_kh", "underheating_kh", "overheating_kh")]]
                                  for n in winners+study["comparators"]+[w+"_rule" for w in winners]]),
                 "![Парные недельные показатели](test-weeks.png)", "## Проверка гипотез"]
    for name in winners:
        change = 100*(values(name, "penalty").mean()/values(BASELINE,"penalty").mean()-1)
        win = (values(name,"penalty") <= .9*values(BASELINE,"penalty")) & (values(name,"energy_kwh") <= 1.05*values(BASELINE,"energy_kwh"))
        rule = name + "_rule"
        fidelity = ((values(rule,"energy_kwh") <= 1.05*values(name,"energy_kwh")) &
                    (values(rule,"discomfort_kh") <= values(name,"discomfort_kh") + 3.5))
        arm = folder.parent / study["variants"][name]
        formulas(arm, seeds)
        exploratory = [s for s in seeds
                       if not json.loads((arm/f"rules-{s}.json").read_text())["compact"]["feasible"]]
        sections += [f"**{name}.** Средний J изменился на {change:+.1f}% относительно прежней KAN 4–1 с тремя точками. "
                     f"Снижение J минимум на 10% при росте энергии до 5% получено в {win.sum()}/9 пар при пороге 6/9. "
                     f"Полиномиальное правило уложилось в допуски энергии и комфорта в {fidelity.sum()}/9 пар "
                     f"при пороге 9/9. На валидации допуски по команде выполнены для {len(seeds)-len(exploratory)}/"
                     f"{len(seeds)} сидов. " + (f"Для сидов {', '.join(map(str,exploratory))} недельная оценка полинома "
                     "носит исследовательский характер. " if exploratory else "") +
                     f"[Правила для каждого сида](../{arm.name}/formulas.md)."]
    sections += ["## Разброс по сидам и неделям", markdown_table(
        ["Seed", "День", "J прежней KAN", *[f"J {n}" for n in winners],
         *[f"Δ энергии к прежней KAN (%), {n}" for n in winners]], [
        [s, d, *[f"{metrics[n,s,d]['penalty']:.2f}" for n in [BASELINE]+winners],
         *[f"{100*(metrics[n,s,d]['energy_kwh']/metrics[BASELINE,s,d]['energy_kwh']-1):+.2f}" for n in winners]]
        for s, d in keys]),
        "Девять измерений объединяют три сида и три недели одного здания. Итог относится к отобранным "
        "архитектурам, указанной инициализации и PPO с фиксированным бюджетом.",
        "## Воспроизведение",
        "В conda tatneft использованы PyTorch "+study["torch_version"]+", FMPy, SciPy, scikit-learn, "
        "NumPy и Matplotlib. Используйте [pykan 0.2.8](https://pypi.org/project/pykan/0.2.8/) и "
        "[efficient-kan на зафиксированном коммите](https://github.com/Blealtan/efficient-kan/tree/7b6ce1c87f18c8bc90c208f6b494042344216b11). "
        "Пакет efficient_kan можно импортировать непосредственно из каталога src этого коммита. "
        "Для хранения зависимостей внутри проекта запускатель включает data/runtime/packages в PYTHONPATH. "
        "Подготовка BOPTEST описана в [разделе о воспроизведении](../../README.md#воспроизведение). "
        f"Для исторических контроллеров требуется weekly.csv [предыдущей серии](../{study['comparison']}/summary.md).",
        "В использованном окружении pykan уже установлен. Официальный архив efficient-kan импортирован "
        "без изменения исходных файлов. Команды для подготовки этой зависимости из корня проекта",
        "```bash\nrev=7b6ce1c87f18c8bc90c208f6b494042344216b11\n"
        "mkdir -p data/runtime/packages/efficient_kan\n"
        'curl -fL "https://codeload.github.com/Blealtan/efficient-kan/zip/$rev" -o data/runtime/efficient-kan.zip\n'
        "echo '4ff81798fe375b18285c9ab6b5125700621c52a703536a4a7113cbbc7c6dec0f  data/runtime/efficient-kan.zip' | sha256sum --check\n"
        "for file in __init__.py kan.py; do\n"
        '    unzip -p data/runtime/efficient-kan.zip "*/src/efficient_kan/$file" > "data/runtime/packages/efficient_kan/$file"\n'
        "done\nunzip -p data/runtime/efficient-kan.zip '*/LICENSE' > data/runtime/packages/efficient_kan/LICENSE\n```",
        "Обучение, тестирование и генерация отчёта",
        "```bash\n"+ "\n".join(f"bash heating/run.sh heating.{m} {folder}" for m in
                                   ["architecture_study","library_test","library_report"])+"\n```"]
    for score, count, name, scores in rank:
        arm = folder.parent / study["variants"][name]
        limit = study["final_episodes"] if name in winners else study["screen_episodes"]
        curves(folder, study, [name], limit, arm/"training.png", 1)
        lines = [f"# {name}", f"Обучаемых параметров актора {count}. Бюджет на сид {limit} эпизодов. "
                 f"Средний минимум валидационного штрафа за первые 64 эпизода {score:.2f}. "
                 f"По сидам 11, 23 и 47 получены {', '.join(f'{v:.2f}' for v in scores)}.",
                 f"[Графики обучения](training.png) · [Протокол, данные и команда запуска](../{folder.name}/summary.md)."]
        if name in winners:
            lines.append(f"Недельный J {values(name,'penalty').mean():.2f}, "
                         f"энергия {values(name,'energy_kwh').mean():.2f} кВт·ч, "
                         f"дискомфорт {values(name,'discomfort_kh').mean():.2f} °C·ч. [Формулы](formulas.md).")
        (arm/"summary.md").write_text("\n\n".join(lines)+"\n")
    (folder/"summary.md").write_text("\n\n".join(sections)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--screen-only", action="store_true")
    args = parser.parse_args()
    report(args.folder, args.screen_only)
