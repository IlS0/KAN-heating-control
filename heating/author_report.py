"""Summarize upstream training trajectories and closed-loop performance."""
import argparse
import csv
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .architecture_report import markdown_table
from .architecture_study import config


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def report(folder):
    cfg = config(folder)
    seeds, days = cfg["seeds"], cfg["plant_test_days"]
    variants = [*cfg["optimizers"],"classes","regression"]
    records = {}
    formulas = ["# Формулы, возвращённые pykan",
                "Входы x₁=(21−Tкомн)/3, x₂=(Tнар−3)/12, x₃=2uпред−1, x₄=(Tниж−18)/3 ограничены "
                "интервалом [−1,1]. Температуры в °C. Каждое выражение ниже уже включает преобразование "
                "u=(1+tanh(z))/2. Числа взяты из symbolic_formula() после последнего fit()."]
    fig, axes = plt.subplots(2,2,figsize=(11,7),layout="constrained")
    for ax,v in zip(axes.flat,variants):
        for s in seeds:
            hist = read(folder/f"history-{v}-{s}.csv")
            steps = (4*cfg["optimizers"][v]["steps"] if v in cfg["optimizers"] else cfg["efficient"]["epochs"])
            if len(hist) != steps:
                raise ValueError(f"Incomplete history {v}/{s}")
            ax.plot(range(1,steps+1),[float(r["validation"]) for r in hist], label=f"seed {s}")
            for r in read(folder/f"weeks-{v}-{s}.csv"):
                name = r["kind"] if v not in cfg["optimizers"] or r["kind"]=="teacher" else v+" "+r["kind"]
                key = name,s,int(r["day"])
                if key in records or int(r["seed"])!=s:
                    raise ValueError(f"Duplicate or mismatched run {key}")
                records[key]=r
            if v in cfg["optimizers"]:
                info = json.loads((folder/f"details-{v}-{s}.json").read_text())
                formulas.extend([f"## {v}, seed {s}",
                                 f"Эпизод учителя {info['teacher_episode']}. Максимальное расхождение между "
                                 f"численным вызовом символьной сети и экспортированным выражением на 1000 "
                                 f"проверочных состояниях {info['export_error']:.3g}.",
                                 "```text\nu = "+info["expression"]+"\n```"])
        if v in cfg["optimizers"]:
            for j in (1,2,3):
                ax.axvline(j*cfg["optimizers"][v]["steps"],ls=":",color=".5",lw=1)
            ax.set(xlabel="Шаг fit(), четыре этапа",ylabel="RMSE логита")
        else:
            ax.set(xlabel="Эпоха",ylabel="Кросс-энтропия" if v=="classes" else "MSE логита")
        ax.set_title(("pykan · " if v in cfg["optimizers"] else "efficient-kan · ")+v)
        ax.set_yscale("log")
        ax.grid(alpha=.2)
    axes.flat[0].legend()
    fig.savefig(folder/"training.png",dpi=145)
    plt.close(fig)
    (folder/"formulas.md").write_text("\n\n".join(formulas)+"\n")
    names = ["teacher","LBFGS numeric","LBFGS symbolic","Adam numeric","Adam symbolic","classes","regression"]
    if len(records)!=len(names)*len(seeds)*len(days):
        raise ValueError("Missing weekly tests")
    for d in days:
        if len({r["weather"] for (n,s,day),r in records.items() if day==d})!=1:
            raise ValueError("Weather differs across paired weeks")

    def vals(name, metric):
        return np.array([float(records[name,s,d][metric]) for s in seeds for d in days])
    rows = []
    for name in names:
        e, h = vals(name,"energy_kwh"), vals(name,"discomfort_kh")
        ok = (e<=1.05*vals("teacher","energy_kwh")) & (h<=vals("teacher","discomfort_kh")+3.5)
        rows.append([name,f"{vals(name,'action_rmse').mean():.4f}",f"{vals(name,'penalty').mean():.2f}",
                     f"{e.mean():.2f}",f"{h.mean():.2f}", "—" if name=="teacher" else f"{ok.sum()}/9"])
    sections = ["# Обучение KAN по примерам авторов",
                "Обе библиотеки обучались с нуля на выходах сохранённой RL-политики отопления "
                "pykan 4–1 (пять интервалов). У каждого из трёх сидов свой учитель, выбранный по валидации в "
                f"[предыдущем эксперименте](../{cfg['teacher_arm']}/summary.md). "
                "Это дистилляция RL-политики с учителем. Оптимизаторы студентов минимизируют ошибку воспроизведения команд.",
                "## Условия",
                "На сид библиотечная create_dataset сгенерировала 1000 обучающих и 1000 независимых проверочных "
                "входов равномерно в нормализованном диапазоне четырёх признаков. Входы и целевые значения "
                "совпадают у всех методов данного сида. Такая выборка включает физически редко посещаемые состояния. "
                "В тесте каждый студент управлял BOPTEST самостоятельно три недели (дни 25, 80, 335). "
                "Это сравнительный тест на погоде из предыдущей серии. Версия FMU фиксируется SHA-256 в heating.building.",
                "В pykan 0.2.8 использована исходная ширина 4–5–1, кубические сплайны, сначала 3 интервала. "
                "Четыре вызова fit(): с регуляризацией 0,001, после prune(), после refine(10), после auto_symbolic(). "
                "У L-BFGS по 50 шагов на этап, lr=1; у Adam по 1000, lr=0,001. Подбор символов на первых "
                "192 обучающих входах из указанного в конфиге набора вещественных функций. "
                "Перед структурными изменениями кеш активаций обновлялся на обучающих входах. При изолированном "
                "скрытом узле после prune() его удаляет prune_node(); перед продолжением проверяется сохранение выхода. "
                "Недельный тест symbolic вычисляет выражение SymPy. "
                f"[Ноутбук авторов]({cfg['pykan_reference']}) · [API fit](https://kindxiaoming.github.io/pykan/kan.html#kan.MultKAN.MultKAN.fit).",
                "В efficient-kan у обоих вариантов скрытый слой шириной 64. В варианте classes сеть предсказывает "
                "ближайший из десяти равномерных уровней мощности, управляет через argmax, обучается по "
                "кросс-энтропии. В варианте regression один выход предсказывает непрерывный логит по MSE. "
                "Оба используют AdamW, lr=0,001, weight_decay=0,0001, батч 64, 10 эпох, ExponentialLR с γ=0,8. "
                f"[Исходный цикл на MNIST]({cfg['efficient_reference']}).",
                "## Итог на фиксированном бюджете",
                "RMSE показывает ошибку команды на проверочных входах. Остальные показатели усреднены по девяти "
                "парам «сид и неделя». Допуск относительно учителя одновременно ограничивает рост расхода 5% "
                "и дополнительный дискомфорт 3,5 °C·ч за неделю. Порог гипотезы — 9 из 9 пар.",
                markdown_table(["Модель","RMSE команды","J / нед.","кВт·ч / нед.","°C·ч / нед.","В допуске"],rows),
                "![Кривые ошибки на проверочных входах](training.png)",
                "Четыре участка графиков pykan соответствуют последовательным вызовам fit(). "
                "Число шагов и стоимость шага различны для двух оптимизаторов. "
                "[Выражения для шести символьных политик](formulas.md).",
                "## Штраф по сидам и неделям", markdown_table(["Seed","День",*names],[
                    [s,d,*[f"{float(records[n,s,d]['penalty']):.2f}" for n in names]] for s in seeds for d in days]),
                "## Воспроизведение", "Из корня репозитория в conda tatneft с зависимостями предыдущей серии "
                "и соответствующими контрольными точками учителя. Pykan обучался на CPU. Устройство efficient-kan "
                "автоматически выбирается по доступности CUDA.",
                "```bash\n"+f"study={folder}\n"+"for seed in 11 23 47; do\n"
                "    for variant in LBFGS Adam classes regression; do\n"
                '        bash heating/run.sh heating.author_training "$study" "$variant" "$seed"\n'
                '    done\ndone\nbash heating/run.sh heating.author_report "$study"\n```']
    (folder/"summary.md").write_text("\n\n".join(sections)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    report(p.parse_args().folder)
