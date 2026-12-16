"""Publish the paired calendar tests and the cold-start mechanism check."""
import argparse
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .architecture_report import markdown_table
from .architecture_study import config
from .frozen_checks import policies
from .paired_rl_report import read


LABEL = {"formula":"Формула", "pykan":"pykan", "MLP":"MLP", "PI":"PI", "clamped":"С удержанием команды на пике"}


def collect(folder, days, names):
    results = {}
    for day in days:
        rows = read(folder/f"metrics-{day}.csv")
        if [r["controller"] for r in rows] != names:
            raise ValueError(f"Incomplete controllers on day {day}")
        for r in rows:
            if int(r["day"]) != day:
                raise ValueError("Day mismatch")
            results[day, r["controller"]] = {k:float(v) if v else np.nan for k,v in r.items() if k != "controller"}
    return results


def val(results, days, name, key):
    return np.array([results[d,name][key] for d in days])


def fmt(value):
    return f"{value:.2f}" if np.isfinite(value) else ">48"


def plot_results(folder, cfg, results):
    days, names = cfg["days"], cfg["controllers"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, layout="constrained")
    for name in names:
        for ax, key, label in zip(axes, ("penalty", "energy_kwh", "discomfort_kh"), ("Штраф J", "кВт·ч", "Дискомфорт, °C·ч")):
            ax.plot(range(len(days)), val(results,days,name,key), "o-", label=LABEL[name], lw=1.2)
            ax.set_ylabel(label)
            ax.grid(alpha=.2)
    axes[0].legend(ncol=4)
    axes[-1].set_xticks(range(len(days)), days)
    axes[-1].set_xlabel("Начальный день четырёхсуточного периода")
    fig.savefig(folder/"periods.png", dpi=150)
    plt.close(fig)


def response_plots(folder, cold_folder, cfg, cold, results, targets):
    commands, turning_c = policies(folder, cfg, config(folder.parent/cfg["source_suite"]))
    ref = cold["response_slice"]
    def at(t):
        return np.clip([(21-t)/3, (ref["outdoor_c"]-3)/12, 2*ref["previous_command"]-1, (ref["lower_c"]-18)/3],
                       -1, 1).astype("float32")
    t = np.linspace(16, 24, 321)
    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(11, 4), layout="constrained")
    for ax, dest, label in zip(axes,(folder,cold_folder),("Обычный старт","После отключения")):
        rows = [r for d in cfg["days"] for r in read(dest/f"trace-{d}.csv") if r["controller"]=="formula"]
        ax.scatter([float(r["pre_room"]) for r in rows], [float(r["command"]) for r in rows], s=5,
                   color="0.5", alpha=.24, label="Посещённые состояния")
        for n in ("formula","pykan"):
            ax.plot(t, [commands[n](at(x)) for x in t], label=f"{LABEL[n]}, фикс. входы")
        ax.axvspan(18,turning_c,color="#e39637",alpha=.13)
        ax.axvline(turning_c,color="#ba6817",lw=1,ls="--")
        ax.set_title(label)
        ax.set_xlabel("Температура перед командой, °C")
    axes[0].set_ylabel("Команда насосу, 0–1")
    axes[0].legend(fontsize=8)
    fig.savefig(cold_folder/"response.png", dpi=150)
    plt.close(fig)
    day = targets[0] if targets else cfg["days"][0]
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    rows = read(cold_folder/f"trace-{day}.csv")
    for n in cold["controllers"]:
        part = [r for r in rows if r["controller"]==n]
        hours = np.arange(len(part)+1)/4
        axes[0].plot(hours,[results[day,n]["start_c"], *[float(r["zone_c"]) for r in part]],label=LABEL[n])
        axes[1].step(hours[:-1],[float(r["command"]) for r in part],where="post",lw=1)
    axes[0].axhline(cold["recovered_c"],ls="--",color="0.4",lw=1)
    axes[0].set(ylabel="Температура, °C",title=f"День {day}, после возвращения управления")
    axes[0].legend(fontsize=8,ncol=3)
    axes[1].set(xlabel="Часы после возврата управления",ylabel="Команда насосу, 0–1")
    fig.savefig(cold_folder/"recovery.png", dpi=150)
    plt.close(fig)
    return turning_c, [[f"{x:.3f}", *[f"{commands[n](at(x)):.4f}" for n in ("formula","pykan","clamped")]]
                       for x in (18, 19, turning_c, 21)], day


def report(cold_folder):
    cold = config(cold_folder)
    folder = cold_folder.parent/cold["holdout"]
    cfg = config(folder)
    days, names = cfg["days"], cfg["controllers"]
    regular = collect(folder, days, names)
    stress = collect(cold_folder, days, cold["controllers"])
    plot_results(folder,cfg,regular)
    f = val(regular,days,"formula","penalty")
    means = [[LABEL[n], *[fmt(val(regular,days,n,k).mean()) for k in ("penalty","energy_kwh","discomfort_kh","underheating","overheating")],
              str(int((f<val(regular,days,n,"penalty")).sum())) if n!="formula" else "—"] for n in names]
    passes = ((val(regular,days,"formula","energy_kwh")<=1.05*val(regular,days,"pykan","energy_kwh")) &
              (val(regular,days,"formula","discomfort_kh")<=val(regular,days,"pykan","discomfort_kh")+.5*cfg["duration_days"]))
    code = (f"```bash\nconda activate tatneft\nstudy={cold_folder}\n"
            "bash heating/run.sh heating.frozen_checks \"$study\"\nbash heating/run.sh heating.frozen_checks_report \"$study\"\n```")
    sections = ["# Четыре замороженных регулятора на новых отрезках погоды",
                "Один FMU BOPTEST с погодой Брюсселя. Десять новых отрезков по 96 часов с отдельным суточным "
                "прогревом штатным PI. Календарная проверка исключила пересечение как оцениваемых отрезков, "
                "так и прогрева с прежним обучением, выбором и тестами. На каждом отрезке у регуляторов "
                "совпали начальные наблюдения, время, наружная температура и расписание комфорта. "
                "Формула и исходная pykan 4–1 с пятью интервалами взяты с сида 47, эпизод 816. "
                "MLP 4–4–1 выбрана ранее по валидации, сид 23, эпизод 312. Формула исполнялась самостоятельно.",
                "Средние за четыре дня. J = кВт·ч + 5 × дискомфорт в °C·ч + 0,03 × сумма изменений команды.",
                markdown_table(["Контроллер","J","кВт·ч","°C·ч","Недогрев","Перегрев","Периодов, где J формулы ниже"],means),
                f"Средний J формулы относительно MLP изменился на {(f.mean()/val(regular,days,'MLP','penalty').mean()-1)*100:+.2f}%. "
                f"При замене исходной pykan формулой допуски энергии (+5%) и дискомфорта (+2 °C·ч за 96 ч) "
                f"соблюдены в {passes.sum()}/{len(days)} периодах при требовании {len(days)}/{len(days)}.",
                "![Результаты по периодам](periods.png)",
                markdown_table(["День","Контроллер","J","кВт·ч","°C·ч"], [[d,LABEL[n],*[fmt(regular[d,n][k]) for k in
                    ("penalty","energy_kwh","discomfort_kh")]] for d in days for n in names]),
                "Периоды относятся к одному погодному году, зданию и выбранным снимкам. Повторные прогоны этих "
                "периодов после отключения отопления относятся к отдельному стресс-тесту. "
                f"[Протокол холодного старта](../{cold_folder.name}/summary.md).",
                "Воспроизведение из корня проекта после [исходного обучения](../"+cfg["budget_study"]+"/summary.md).",code]
    (folder/"summary.md").write_text("\n\n".join(sections)+"\n")
    targets = [d for d in days if stress[d,"formula"]["start_c"] <= cold["target_start_c"]]
    turning, slice_rows, example = response_plots(folder,cold_folder,cfg,cold,stress,targets)
    coverage = []
    for label, results in [("Обычный старт",regular),("После отключения",stress)]:
        total = int(val(results,days,"formula","steps").sum())
        visits = int(val(results,days,"formula","visits").sum())
        clipped = int(val(results,days,"formula","below_clip").sum())
        coverage.append([label,total,visits,f"{100*visits/total:.2f}%",clipped])
    cold_text = ["# Реакция формулы на остывание и восстановление после отключения",
                 f"Из аргумента tanh найден внутренний экстремум по комнатной температуре при {turning:.4f} °C. "
                 "Между 18 °C и этим максимумом команда формулы убывает по мере остывания при остальных "
                 "фиксированных входах. Ниже 18 °C вход ограничивается. На графике линии рассчитаны при "
                 "3 °C снаружи, прошлой команде 0,25 и нижней границе 21 °C. Точки показывают реальные команды "
                 "при меняющихся входах во всех десяти прогонах формулы.",
                 markdown_table(["В комнате, °C","Формула","pykan","Удержание на пике"], slice_rows),
                 "![Сечения и посещённые состояния](response.png)",
                 markdown_table(["Сценарий","Решений","18 < T < максимум","Доля решений","T ≤ 18"],coverage),
                 f"После одинакового PI-прогрева отопление выключалось до первого отсчёта ≤18,5 °C либо до "
                 f"48 часов. Цель достигнута в {len(targets)}/{len(days)} периодах. "
                 "С момента возврата управления отсчитывались 48 часов и метрики. Время восстановления — конец "
                 "первых двух часов подряд, в течение которых все 15-минутные отсчёты были ≥20,5 °C. "
                 "Знак >48 означает отсутствие такого интервала. Диагностический вариант при температуре ниже пика "
                 "вычисляет команду при температуре пика и фактических остальных входах.",
                 markdown_table(["День","Без нагрева, ч","Старт, °C", *[LABEL[n]+", ч" for n in cold["controllers"]]],
                                [[d,fmt(stress[d,"formula"]["outage_h"]),fmt(stress[d,"formula"]["start_c"]),
                                  *[fmt(stress[d,n]["recovered_h"]) for n in cold["controllers"]]] for d in days])]
    if targets:
        rows = []
        for n in cold["controllers"]:
            times = val(stress,targets,n,"recovered_h")
            mean_time = fmt(times.mean()) if np.isfinite(times).all() else "—"
            rows.append([LABEL[n],f"{np.isfinite(times).sum()}/{len(times)}",mean_time,*[fmt(val(stress,targets,n,k).mean()) for k in
                         ("penalty","energy_kwh","underheating","overheating")]])
        cold_text += ["Средние за 48 часов только для стартов, достигших цели.",
                      markdown_table(["Контроллер","Восстановился","Среднее время, ч","J","кВт·ч","Недогрев, °C·ч","Перегрев, °C·ч"],rows)]
        delta = val(stress,targets,"clamped","underheating")-val(stress,targets,"formula","underheating")
        cold_text.append(f"Удержание на пике изменило средний недогрев на {delta.mean():+.3f} °C·ч. "
                         f"Недогрев снизился в {sum(delta < -1e-8)}/{len(targets)} сценариях. "
                         f"Гипотеза о снижении среднего недогрева {'подтвердилась' if delta.mean()<0 else 'не подтвердилась'} "
                         "на этих сценариях. Это вмешательство только в зависимость от температуры комнаты.")
        cold_text.append(markdown_table(["День холодного старта","Недогрев формулы, °C·ч","Недогрев с удержанием, °C·ч"],
                         [[d,fmt(stress[d,"formula"]["underheating"]),fmt(stress[d,"clamped"]["underheating"])] for d in targets]))
    else:
        cold_text.append("Целевой холодный старт не реализовался. Гипотеза о восстановлении из 18,5 °C осталась непроверенной.")
    cold_text += [f"Пример траектории, день {example}.", "![Восстановление температуры и команды](recovery.png)",
                  f"[Испытания при обычном старте](../{folder.name}/summary.md).",code]
    (cold_folder/"summary.md").write_text("\n\n".join(cold_text)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cold_folder", type=Path)
    report(parser.parse_args().cold_folder)
