"""Publish paired RL outcomes and coverage of the historical experiments."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from matplotlib import pyplot as plt
import numpy as np

from .architecture_report import draw_curve, markdown_table
from .architecture_study import config, load, ranking
from .paired_rl import files, finalists


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def outcomes(folder):
    result=defaultdict(dict)
    weather={}
    for path in folder.glob("test-*.csv"):
        for r in read(path):
            group,name,budget=r["group"],r["controller"],int(r["budget"])
            s,d=int(r["seed"]),int(r["day"])
            if weather.setdefault((group,d),r["weather"])!=r["weather"]:
                raise ValueError(f"Unpaired weather {path}")
            target=result[group,budget,name]
            if (s,d) in target:
                raise ValueError(f"Duplicate measurement {group}, {name}, {s}, {d}")
            target[s,d]={k:float(r[k]) for k in ("energy_kwh","discomfort_kh","penalty","variation",
                                                  "underheating_kh","overheating_kh")}
            for key,v in target[s,d].items():
                if not np.isfinite(v):
                    raise ValueError(f"Nonfinite {key} in {path}")
    return result


def entries(records,cfg,group,budget,name):
    days=[12] if group=="plant" else cfg["tests"][group]
    baseline=name in ("PI","constant","hold","fixed_0.15","fixed_0.65")
    data=records[group,0 if baseline else budget,name]
    seeds=[0] if baseline else cfg["seeds"]
    if set(data)!={(s,d) for s in seeds for d in days}:
        raise ValueError(f"Incomplete group {group}, {budget}, {name}")
    return [data[0 if baseline else s,d] for s in cfg["seeds"] for d in days]


def numbers(rows,key):
    return np.array([r[key] for r in rows])


def within(rows,base,duration):
    return ((numbers(rows,"energy_kwh")<=1.05*numbers(base,"energy_kwh")) &
            (numbers(rows,"discomfort_kh")<=numbers(base,"discomfort_kh")+.5*duration))


def means(rows):
    return [f"{np.mean(numbers(rows,key)):.2f}" for key in ("penalty","energy_kwh","discomfort_kh")]


def curves(folder,cfg,names,limit,filename,cols):
    rows=int(np.ceil(len(names)/cols))
    fig,axes=plt.subplots(rows,cols,squeeze=False,figsize=(cols*4.25,rows*2.35+1),
                          sharex=True,sharey=True,layout="constrained")
    for name,ax in zip(names,axes.flat):
        histories=[load(files(folder,name,s)[1])["history"] for s in cfg["seeds"]]
        draw_curve(ax,histories,cfg["seeds"],limit)
        ax.set_title(name)
    for ax in list(axes.flat)[len(names):]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8)
    fig.supxlabel("Завершённые эпизоды PPO")
    fig.supylabel("Валидационный J за 48 часов")
    fig.savefig(filename,dpi=145)
    plt.close(fig)


def curve_continued(folder,cfg):
    fig,axes=plt.subplots(2,3,figsize=(12,6),sharey=True,layout="constrained")
    for ax,mode in zip(axes.flat,["numeric","symbolic","MLP","hidden","pruned"]):
        for seed in cfg["seeds"]:
            rows=read(folder/f"continued-{mode}-{seed}.csv")
            ax.plot([int(r["episode"]) for r in rows],[float(r["validation_penalty"]) for r in rows],".-",label=str(seed))
        ax.set_title(mode)
        ax.grid(alpha=.22)
    axes.flat[-1].set_visible(False)
    axes.flat[0].legend()
    fig.supxlabel("Дополнительные эпизоды PPO")
    fig.supylabel("Валидационный J за 48 часов")
    fig.savefig(folder/"continuation.png",dpi=145)
    plt.close(fig)


def trajectories(folder,cfg):
    fig,axes=plt.subplots(2,3,figsize=(14,6),sharex=True,sharey="row",layout="constrained")
    ref=cfg["reference"]
    for column,day in enumerate(cfg["tests"]["matrix"]):
        ax,cmd=axes[:,column]
        for i,(name,label) in enumerate([(ref,"pykan"),(ref+"_rule","Формула"),("MLP","MLP")]):
            rows=read(folder/f"trace-{name}-11-{day}.csv")
            t=(np.array([float(r["time_s"]) for r in rows])/86400-day)
            if i==0:
                ax.fill_between(t,[float(r["lower_c"]) for r in rows],[float(r["upper_c"]) for r in rows],
                                alpha=.13,color="green",label="Комфорт")
            ax.plot(t,[float(r["zone_c"]) for r in rows],label=label,lw=1)
            cmd.plot(t,[float(r["modulation"]) for r in rows],lw=.9)
        ax.set_title(f"Начало в день {day}")
    axes[0,0].set_ylabel("Температура, °C")
    axes[1,0].set_ylabel("Команда насосу")
    axes[0,0].legend(fontsize=8)
    fig.supxlabel("Сутки с начала недели")
    fig.savefig(folder/"trajectories.png",dpi=145)
    plt.close(fig)


def responses(folder,arm,name,seeds):
    fig,axes=plt.subplots(2,2,figsize=(8,5.5),sharey=True,layout="constrained")
    labels=["В комнате, °C","Снаружи, °C","Предыдущая команда","Нижняя уставка, °C"]
    for seed in seeds:
        rows=read(folder/f"response-{name}-{seed}.csv")
        for i,ax in enumerate(axes.flat):
            curve=[r for r in rows if int(r["feature"])==i]
            t=numbers(curve,"x").astype(float)
            physical=[21-3*t,3+12*t,(t+1)/2,18+3*t][i]
            line,=ax.plot(physical,numbers(curve,"actor").astype(float),label=str(seed))
            ax.plot(physical,numbers(curve,"formula").astype(float),"--",color=line.get_color())
            ax.set_xlabel(labels[i])
            ax.set_ylim(-.02,1.02)
    axes.flat[0].legend(title="Seed")
    fig.supylabel("Команда насосу")
    fig.savefig(arm/"responses.png",dpi=145)
    plt.close(fig)


def report(folder,screen_only):
    cfg=config(folder)
    seeds,ref=cfg["seeds"],cfg["reference"]
    ranked=ranking(folder)
    selected=finalists(folder)
    arms=list(cfg["variants"])
    curves(folder,cfg,arms,64,folder/"screen.png",3)
    mlp_scores=[min(r["validation_penalty"] for r in load(files(folder,"MLP",s)[1])["history"] if r["episode"]<=64)
                for s in seeds]
    rows=[["MLP 4–4–1",25,*[f"{i:.2f}" for i in mlp_scores],f"{np.mean(mlp_scores):.2f}"]]
    for score,size,name,scores in ranked:
        arm=cfg["variants"][name]
        rows.append([f"[{name}](../{arm}/config.json)",size,*[f"{i:.2f}" for i in scores],f"{score:.2f}"])
    sections=["# pykan и MLP в обучении с подкреплением",
              "Актор получает четыре нормализованных наблюдения и выбирает модуляцию теплового насоса. "
              "Источник обучения — награда BOPTEST. Обе архитектуры используют один PPO, критик 4–32–1, "
              "одинаковые начальные команды, погодные дни, сиды и бюджеты по взаимодействиям. "
              "Штраф J = электроэнергия в кВт·ч + 5 × дискомфорт в °C·ч + 0,03 × сумма изменений команды. "
              "Дискомфорт интегрируется по времени за пределами переменного диапазона комфорта.",
              "У pykan 0.2.8 использован библиотечный KAN с кубическими B-сплайнами, ветвью SiLU и сеткой "
              "от 3 до 9 интервалов. PPO оптимизирует вероятность выбранных действий по преимуществам, "
              "оценённым по наградам. MLP имеет один скрытый слой из четырёх нейронов с tanh. "
              "Число параметров актора в таблице исключает критик и общий для обоих вариантов параметр шума.",
              "## Отбор при бюджете 64 эпизода",
              "По каждому сиду взят минимум J на валидации (два отрезка по 48 часов, каждые 8 эпизодов). "
              "Для продолжения выбраны исходная 4–1 с пятью интервалами и две лучшие альтернативы. "
              "У 5 архитектур использованы ранее обученные снимки 64-го эпизода под тем же PPO. Исходную "
              "архитектуру и MLP запустили заново, чтобы сохранить соответствующие снимки для всех трёх бюджетов.",
              markdown_table(["Актор","Параметры",*seeds,"Средний J"],rows),
              "![Валидационные штрафы по всем архитектурам](screen.png)",
              "Финалисты: "+", ".join(selected)+"."]
    if screen_only:
        (folder/"summary.md").write_text("\n\n".join(sections)+"\n")
        return
    records=outcomes(folder)
    curves(folder,cfg,["MLP",*selected],256,folder/"finalists.png",2)
    curves(folder,cfg,[ref,"MLP",ref+"_LBFGS","MLP_LBFGS"],32,folder/"optimizers.png",2)
    curve_continued(folder,cfg)
    trajectories(folder,cfg)

    def vals(g,b,n):
        return entries(records,cfg,g,b,n)

    def mean_j(b,n):
        return numbers(vals("matrix",b,n),"penalty").mean()

    best64=min(arms,key=lambda n: mean_j(64,n))
    best256=min(selected,key=lambda n: mean_j(256,n))
    counts=within(vals("matrix",256,best256),vals("matrix",256,"MLP"),7)
    sections[1:1]=["## Основной результат",
                    f"На трёх сравнительных неделях (дни 25, 80, 335) при бюджете 64 эпизода минимальный "
                    f"средний J среди 12 KAN составил {mean_j(64,best64):.2f} ({best64}), у MLP — "
                    f"{mean_j(64,'MLP'):.2f}. При бюджете 256 эпизодов минимальный средний J среди трёх "
                    f"финалистов составил {mean_j(256,best256):.2f} ({best256}), у MLP — {mean_j(256,'MLP'):.2f}. "
                    f"Эта KAN укладывалась в допуски энергии и комфорта относительно MLP в {counts.sum()}/9 "
                    "пар при пороге 8/9. Это описательное сравнение на тесте, отдельное от отбора по валидации."]

    def table(group,budget,names):
        duration=2 if group=="pilot" else 7
        ref_mlp=vals(group,budget,"MLP")
        rows=[]
        for n in names:
            v=vals(group,budget,n)
            if n.endswith("_rule"):
                basis=n.removesuffix("_rule")
            elif n.endswith("_LBFGS"):
                basis="MLP_LBFGS"
            else:
                basis="MLP"
            paired=vals(group,budget,basis) if basis!="MLP" else ref_mlp
            score="—" if n==basis else f"{within(v,paired,duration).sum()}/9"
            rows.append([n,*means(v),basis if n!=basis else "—",score])
        return markdown_table(["Контроллер","J","кВт·ч","°C·ч","Сравнение","В допусках"],rows)

    sections+=["## Тест на 48 часов при бюджете 32 эпизода",
               "Тестовые дни 22, 114, 332. Для каждой пары допуски — до +5% энергии и +0,5 °C·ч дискомфорта "
               "в сутки. Для паритета с MLP порог 8/9, для замены численного актора формулой 9/9. PI, постоянная "
               "команда и удержание предыдущего значения выступают только контрольными регуляторами.",
               table("pilot",32,["PI","MLP",ref,ref+"_rule"]),
               "## Недельный перенос и отключение обратной связи",
               "Дни 124, 279, 352. Бюджет 32 эпизода. fixed_room заменяет только показание температуры комнаты "
               "на 21 °C. Реальная комнатная температура участвует в расчёте дискомфорта. "
               f"Постоянная команда {json.loads((folder/'constant.json').read_text()):.2f} выбрана на валидации.",
               table("weekly",32,["PI","constant","MLP","MLP_fixed_room",ref,ref+"_fixed_room",ref+"_rule"])]
    for n in ("MLP",ref):
        j=numbers(vals("weekly",32,n),"penalty")
        fixed=numbers(vals("weekly",32,n+"_fixed_room"),"penalty")
        const=numbers(vals("weekly",32,"constant"),"penalty")
        passed=((j<=.95*fixed)&(j<=.95*const)).sum()
        sections.append(f"{n}: снижение штрафа хотя бы на 5% одновременно против отключённого датчика и "
                        f"постоянной команды в {passed}/9 пар при требовании 6/9.")
    sections+=["## Дополнительные недели и удержание команды",
               "На днях 54, 95 и 290 повторён погодный тест прежнего эксперимента с демонстрациями. "
               "Здесь обе сравниваемые политики обучены только по вознаграждению. У hold команда равна "
               "предыдущей фактической модуляции на каждом шаге.",
               table("additional",32,["PI","hold","MLP",ref,ref+"_rule"]),
               "## Продление с 32 до 256 эпизодов",
               "Для каждого бюджета выбирается лучший доступный снимок по валидации. Тестовые недели одинаковы "
               "(68, 138, 324). Кривые показывают фактические валидационные оценки.",
               table("long",32,["MLP",ref,ref+"_rule"]),
               table("long",256,["PI","MLP",*selected,*[n+"_rule" for n in selected]]),
               "![Валидационные кривые до 256 эпизодов](finalists.png)"]
    for n in ("MLP",ref):
        a,b=[numbers(vals("long",budget,n),"penalty") for budget in (32,256)]
        sections.append(f"{n}: средний J {a.mean():.2f} → {b.mean():.2f}, снижение в {(b<a).sum()}/9 пар.")
    sections+=["## Недельный тест матрицы архитектур",
               "Отдельные дни 25, 80 и 335, общая шкала штрафа. При 64 эпизодах оценены все 12 KAN и MLP. "
               "При 256 эпизодах оценены три финалиста, их выражения и MLP. Архитектурный отбор делался "
               "исключительно по валидации. Эти тестовые недели уже использовались в прежних исследованиях.",
               table("matrix",64,["MLP",*[r[2] for r in ranked]]),
               table("matrix",256,["PI","MLP",*selected,*[n+"_rule" for n in selected]]),
               "Температура и команда на всех трёх неделях для сида 11. Здесь показаны исходная 4–1 с пятью "
               "интервалами, её напрямую извлечённая формула и MLP при бюджете 256 эпизодов.",
               "![Недельные траектории температуры и команды](trajectories.png)"]
    for n in selected[1:]:
        a,b=vals("matrix",256,n),vals("matrix",256,ref)
        passed=((numbers(a,"penalty")<=.9*numbers(b,"penalty"))&
                (numbers(a,"energy_kwh")<=1.05*numbers(b,"energy_kwh"))).sum()
        sections.append(f"{n} выполнила критерий улучшения против {ref} в {passed}/9 пар при требовании 6/9.")
    sections+=["## PPO с Adam и L-BFGS",
               "Один и тот же PPO-loss по награде и 32 эпизода на сид. Adam — обычные мини-батчи и отсечение "
               "нормы градиента 0,5. У L-BFGS полный rollout, lr=0,1, до 5 внутренних итераций и поиск длины "
               "шага strong Wolfe, история кривизны очищается между rollout. Это сравнение двух режимов "
               "оптимизации при равном числе действий в здании; количество вычислений градиента различается.",
               table("pilot",32,["MLP",ref,"MLP_LBFGS",ref+"_LBFGS",ref+"_LBFGS_rule"]),
               table("weekly",32,["MLP",ref,"MLP_LBFGS",ref+"_LBFGS",ref+"_LBFGS_rule"]),
               "![Кривые PPO при двух оптимизаторах](optimizers.png)",
               "## Символьная политика и дополнительное обучение по награде",
               "auto_symbolic() заменяет функции рёбер непосредственно у PPO-актора, symbolic_formula() "
               "экспортирует выражение. Учтены внешнее смещение и преобразование u=(1+tanh(z))/2. "
               "Недельный тест формул исполняет выражения SymPy через NumPy. Исходные нелинейные функции "
               "подбирались на 257 точках без тестовых недель. Проверка экспорта — на состояниях валидации "
               "и 4096 независимых входах. [Все выражения и ошибки](formulas.md).",
               "Для исходной pykan сравнили исходное выражение с его версией после ещё 32 эпизодов PPO. "
               "Оптимизировались коэффициенты выбранных функций и выходное смещение по вознаграждению. "
               "Параллельные численные контроли pykan и MLP получили те же дополнительные эпизоды. "
               "Все ветви стартовали из выбранного на бюджете 256 снимка, с новым Adam и парными потоками погоды и шума.",
               markdown_table(["Вариант","J","кВт·ч","°C·ч"],[[name,*means(vals("matrix",b,name))] for b,name in
                    [(256,ref+"_rule"),(288,"continued_symbolic"),(256,ref),(288,"continued_numeric"),
                     (256,"MLP"),(288,"continued_MLP")]]),
               "![Кривые дополнительного обучения](continuation.png)"]
    base,ft=[numbers(vals("matrix",b,n),"penalty") for b,n in [(256,ref+"_rule"),(288,"continued_symbolic")]]
    continued_mlp=numbers(vals("matrix",288,"continued_MLP"),"penalty")
    sections.append(f"Дообучение выражения снизило J минимум на 5% в {(ft<=.95*base).sum()}/9 пар "
                    f"при требовании 6/9. Относительно MLP с тем же бюджетом выражение дало меньший J в "
                    f"{(ft<continued_mlp).sum()}/9 пар. Разбивка ниже показывает зависимость результата от сида.")
    sections.append(markdown_table(["Seed","Средний J формулы","Средний J численной pykan","Средний J MLP"],
                    [[s,*[f"{numbers([records['matrix',288,n][s,d] for d in cfg['tests']['matrix']], 'penalty').mean():.2f}"
                          for n in ("continued_symbolic","continued_numeric","continued_MLP")]] for s in seeds]))
    structural=cfg["prune_refine"]["source"]
    sections+=["## Встроенные prune() и refine() с продолжением PPO",
               f"Дополнительная проверка для {structural}, выбранной по валидации как лучший финалист со скрытым слоем. "
               "На исходных тренировочных днях собраны наблюдения без целевых действий. Одна ветвь использует "
               "штатное отсечение pykan и уточнение сетки до 10 интервалов, вторая сохраняет исходную структуру. "
               "Обе получили ещё 32 эпизода взаимодействия с симулятором. В качестве контроля приведена MLP "
               "с тем же дополнительным бюджетом. Формулы извлечены из дообученных акторов.",
               markdown_table(["Seed","Скрытых узлов до","После","Активные рёбра по слоям"], [
                   [s,info["width_before"][0],info["width_after"][0],str(info["active_edges"])] for s in seeds
                   for info in [json.loads((folder/f"structural-{s}.json").read_text())]]),
               markdown_table(["Контроллер","J","кВт·ч","°C·ч"],[[n,*means(vals("matrix",288,n))]
                   for n in ["continued_MLP","continued_hidden","continued_pruned",
                             "continued_hidden_rule","continued_pruned_rule"]])]
    old,new=[numbers(vals("matrix",288,n),"penalty") for n in ["continued_hidden","continued_pruned"]]
    sections.append(f"Снижение J минимум на 5% после изменения структуры получено в {(new<=.95*old).sum()}/9 пар "
                    "при пороге 6/9.")
    sections+=["## Сопоставление отдельных пар на финальном тесте",
               markdown_table(["Seed","День", "J MLP",*[f"J {n}" for n in selected]],
                  [[s,d,*[f"{records['matrix',256,n][s,d]['penalty']:.2f}" for n in ["MLP",*selected]]]
                   for s in seeds for d in cfg["tests"]["matrix"]]),
               "## Проверка симулятора",
               "День 12, 48 часов с одинаковым PI-прогревом.",
               markdown_table(["Управление","J","кВт·ч","°C·ч"],[[n,*means(vals("plant",0,n))]
                              for n in ["PI","fixed_0.15","fixed_0.65"]]),
               "## Воспроизведение и границы результата",
               "Один тепловой насос, одна зона и один погодный год. Одни и те же недели используются для разных "
               "архитектур, поэтому девять пар не являются независимыми зданиями. Выводы ограничены бюджетом. "
               "В conda tatneft нужны PyTorch, pykan 0.2.8, NumPy, SymPy, Matplotlib, FMPy и исходный FMU. "
               "Сохранённые в Git [параметры PPO и SHA-256 FMU](../"+cfg["source"]+"/config.json) и "
               "[подготовка данных](../../README.md#воспроизведение) позволяют повторить обучение. "
               "При отсутствии локальных архивных весов 64-эпизодные запуски обучаются с нуля.",
               "```bash\n"+f"study={folder}\n"+'bash heating/run.sh heating.paired_rl "$study"\n'
               'for phase in early screen final continue structure; do\n    bash heating/run.sh heating.paired_rl_test "$study" "$phase"\ndone\n'
               'bash heating/run.sh heating.paired_rl_report "$study"\n```']
    formulas=["# Выражения управления, извлечённые из RL-акторов pykan",
              "u — команда насосу в [0,1]. x₁=(21−Tкомн)/3, x₂=(Tнар−3)/12, x₃=2uпред−1, "
              "x₄=(Tниж−18)/3. Нормализованные наблюдения ограничены диапазоном [−1,1]. "
              "RMSE показывает отклонение от численной политики на 384 состояниях валидации. "
              "Для продолженного выражения проверяется совпадение с его собственной дообученной символьной сетью."]
    for path in sorted(folder.glob("formula-*.json")):
        data=json.loads(path.read_text())
        formulas.extend(["## "+path.stem.removeprefix("formula-"),
                         f"Выбранный эпизод {data['episode']}, RMSE команды {data['action_rmse']:.5f}, "
                         f"максимальная ошибка экспорта {data['export_max']:.2g}.",
                         "```text\nu = "+data["expression"]+"\n```"])
    (folder/"formulas.md").write_text("\n\n".join(formulas)+"\n")
    for score,size,n,scores in ranked:
        arm=folder.parent/cfg["variants"][n]
        budget=256 if n in selected else 64
        curves(folder,cfg,[n],budget,arm/"training.png",1)
        txt=[f"# {n}",f"{size} параметров актора. Средний минимум валидационного штрафа при бюджете 64 "
             f"эпизода составил {score:.2f}. Бюджет на сид {budget}.",
             markdown_table(["Политика","J / неделю","кВт·ч / неделю","°C·ч / неделю"],
                            [[k,*means(vals("matrix",budget,k))] for k in [n,"MLP"]]),
             f"[Кривые](training.png) · [Протокол, версии и команды воспроизведения](../{folder.name}/summary.md)."]
        if n in selected:
            responses(folder,arm,n,seeds)
            txt.append("На сечениях меняется один вход. Остальные фиксированы на комнатной температуре 21 °C, "
                       "наружной 3 °C, предыдущей команде 25% и нижней уставке 21 °C. Сплошная линия — "
                       "исходная RL-политика, пунктирная — извлечённая формула. [Графики отклика](responses.png).")
        (arm/"summary.md").write_text("\n\n".join(txt)+"\n")
    (folder/"summary.md").write_text("\n\n".join(sections)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--screen-only",action="store_true")
    args=p.parse_args()
    report(args.folder,args.screen_only)
