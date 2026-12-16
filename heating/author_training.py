"""Supervised distillation of heating PPO policies using the two upstream KAN recipes."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import sympy as sp
import torch
from torch.utils.data import DataLoader, TensorDataset

from .architecture_study import config, load, policy_for
from .building import Building
from .pilot import write_csv
from .weekly import episode


def command_from_logits(z):
    return (1 + z.tanh()) / 2


def native_pykan(folder, cfg, opt, seed, data):
    from kan import KAN
    if version("pykan") != cfg["pykan_version"]:
        raise ValueError("Unexpected pykan version")
    path = folder / "checkpoints" / f"{opt}-{seed}"
    path.mkdir(parents=True, exist_ok=True)
    model = KAN(width=list(cfg["width"]), grid=cfg["grid"], k=cfg["k"], seed=seed,
                ckpt_path=str(path), auto_save=False)
    x = data["train_input"]
    history = []

    def fit(stage, lamb=0.):
        result = model.fit(data, opt=opt, **cfg["optimizers"][opt], lamb=lamb, log=50)
        history.extend(dict(stage=stage, step=j+1, train=float(tr), validation=float(va))
                       for j,(tr,va) in enumerate(zip(result["train_loss"],result["test_loss"])))
        if not np.isfinite(history[-1]["validation"]):
            raise FloatingPointError(f"Nonfinite loss after {stage}")

    def cache_train(states):
        model.save_act = True
        with torch.no_grad():
            model(states)

    fit("sparse", cfg["sparsity"])
    cache_train(x)
    model = model.prune()
    model.auto_save = False
    # Edge pruning can leave an isolated node. A constant hidden input has a
    # zero-width adaptive spline grid. Remove only nodes with zero output mask.
    live = torch.where(model.act_fun[1].mask.any(dim=1))[0].tolist()
    if len(live) < model.act_fun[1].in_dim:
        cache_train(x)
        with torch.no_grad():
            before = model(x).clone()
        model = model.prune_node(active_neurons_id=[live])
        model.auto_save = False
        with torch.no_grad():
            torch.testing.assert_close(model(x), before)
    fit("pruned")
    cache_train(x)
    model = model.refine(cfg["refined_grid"])
    model.auto_save = False
    fit("refined")
    model.saveckpt(str(path / "numeric"))
    numeric = KAN.loadckpt(str(path / "numeric"))
    cache_train(x[:cfg["symbolic_calibration_count"]])
    model.symbolic_enabled = True
    model.auto_symbolic(lib=cfg["symbolic_candidates"])
    if any(layer.mask.count_nonzero().item() for layer in model.act_fun):
        raise ValueError("Symbolic conversion left numerical edges")
    fit("symbolic")
    with torch.no_grad():
        expressions, symbols = model.symbolic_formula()
    formula = (1 + sp.tanh(expressions[0]))/2
    execute = sp.lambdify(symbols, formula, modules="numpy", cse=True)

    def symbolic_command(states):
        array = states.detach().cpu().double().numpy()
        u = np.asarray(execute(*array.T), dtype=float)
        return torch.as_tensor(np.broadcast_to(u,array.shape[:-1]).copy()).reshape(-1,1)

    with torch.no_grad():
        check = data["test_input"]
        delta = (symbolic_command(check)-command_from_logits(model(check))).abs().max().item()
    if not np.isfinite(delta) or delta > 1e-4:
        raise ValueError(f"Exported formula differs from native symbolic output by {delta}")
    model.saveckpt(str(path / "symbolic"))
    info = dict(expression=str(formula), export_error=delta, width=model.width,
                edge_functions=[layer.funs_name for layer in model.symbolic_fun])
    return {"numeric":lambda x: command_from_logits(numeric(x)), "symbolic":symbolic_command}, history, info


def native_efficient(folder, cfg, mode, seed, data):
    from efficient_kan import KAN, kan
    if hashlib.sha256(Path(kan.__file__).read_bytes()).hexdigest() != cfg["efficient_module_sha256"]:
        raise ValueError("Unexpected efficient-kan source")
    spec = cfg["efficient"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(seed)
    classes = spec["classes"]
    classification = mode == "classes"
    model = KAN([4,spec["hidden"],classes if classification else 1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=spec["lr"],weight_decay=spec["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer,gamma=spec["gamma"])
    criterion = torch.nn.CrossEntropyLoss() if classification else torch.nn.MSELoss()

    def loader(split):
        y = data[split+"_label"]
        if classification:
            y = (command_from_logits(y[:,0])*(classes-1)).round().long()
        return DataLoader(TensorDataset(data[split+"_input"],y),batch_size=spec["batch"],shuffle=split=="train")

    train, val = loader("train"), loader("test")
    history = []
    for epoch in range(spec["epochs"]):
        def run(batches, train_mode):
            model.train(train_mode)
            total = 0.
            with torch.set_grad_enabled(train_mode):
                for x,y in batches:
                    loss = criterion(model(x.to(device)), y.to(device))
                    if train_mode:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += float(loss.detach())*len(x)
            return total/len(batches.dataset)
        history.append(dict(stage=mode,step=epoch+1,train=run(train,True),validation=run(val,False)))
        scheduler.step()
    model.cpu().eval()
    torch.save(model.state_dict(),folder/"checkpoints"/f"{mode}-{seed}.pt")

    def command(x):
        pred = model(x)
        if classification:
            return pred.argmax(dim=1,keepdim=True).float()/(classes-1)
        return command_from_logits(pred)
    return {mode:command},history,dict(device=device)


def run(folder, variant, seed):
    from kan.utils import create_dataset
    torch.set_num_threads(1)
    cfg = config(folder)
    if seed not in cfg["seeds"]:
        raise ValueError("Seed absent from study")
    arm = folder.parent/cfg["teacher_arm"]
    teacher = policy_for(config(arm),seed)
    best = load(arm/"checkpoints"/f"resume-KAN-{seed}.pt")["best"]
    teacher.load_state_dict(best["policy"])
    with torch.no_grad():
        data = create_dataset(teacher.actor,n_var=4,train_num=cfg["train_count"],
                              test_num=cfg["validation_count"],seed=seed)
    if variant in cfg["optimizers"]:
        commands, history, info = native_pykan(folder,cfg,variant,seed,data)
    else:
        commands, history, info = native_efficient(folder,cfg,variant,seed,data)
    write_csv(folder/f"history-{variant}-{seed}.csv",history)
    info["teacher_episode"] = best["episode"]
    (folder/f"details-{variant}-{seed}.json").write_text(json.dumps(info,indent=2))
    results = []
    building = Building()
    try:
        if variant == "LBFGS":
            commands["teacher"] = lambda x: command_from_logits(teacher.actor(x)).reshape(-1,1)
        with torch.no_grad():
            for kind, predict in commands.items():
                target = command_from_logits(data["test_label"])
                diff = predict(data["test_input"]).reshape_as(target)-target
                for day in cfg["plant_test_days"]:
                    def command(state):
                        return float(predict(torch.from_numpy(state)[None]).item())
                    trace, m = episode(building,day,cfg["duration_days"],command)
                    weather = np.round([r["outdoor_c"] for r in trace],5).astype("<f8")
                    results.append(dict(kind=kind,variant=variant,seed=seed,day=day,
                                        action_rmse=diff.square().mean().sqrt().item(),
                                        weather=hashlib.sha256(weather.tobytes()).hexdigest(),**m))
    finally:
        building.close()
    write_csv(folder/f"weeks-{variant}-{seed}.csv",results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("variant",choices=["Adam","LBFGS","classes","regression"])
    p.add_argument("seed",type=int)
    args = p.parse_args()
    run(args.folder,args.variant,args.seed)
