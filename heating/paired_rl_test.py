"""Paired closed-loop tests, sensor interventions, and direct pykan formula export."""
import argparse
from copy import deepcopy
from functools import partial
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .architecture_study import config, load, policy_for
from .building import Building, DAY, STEP
from .direct_symbolic import export, symbolize
from .long_training import save_state
from .paired_rl import finalists, snapshot
from .pilot import write_csv
from .train import Policy, evaluate, training_checks
from .weekly import best_constant, episode, fixed_room


def policy_at(folder,name,seed,budget):
    cfg=config(folder)
    base=name.removesuffix("_LBFGS")
    policy=Policy("MLP") if base=="MLP" else policy_for(config(folder.parent/cfg["variants"][base]),seed)
    best=load(snapshot(folder,name,seed,budget))
    policy.load_state_dict(best["policy"])
    return policy.eval(), best["episode"]


def convert(actor,spec):
    count=spec["calibration_points"]
    if actor.net.depth==1:
        inputs=torch.linspace(-1,1,count)[:,None].repeat(1,4)
    else:
        rng=torch.Generator().manual_seed(spec["calibration_seed"])
        inputs=2*torch.rand((count,4),generator=rng)-1
    symbolize(actor,inputs,spec["candidates"],spec["weight_simple"])


def formula_entry(actor,states,original):
    expression, numeric=export(actor)
    def command(x):
        return numeric(*np.asarray(x,dtype=float).T)
    probe=np.vstack([states,np.random.default_rng(42).uniform(-1,1,(4096,4)).astype("float32")])
    with torch.no_grad():
        true=(1+actor(torch.from_numpy(probe)).tanh().numpy())/2
    delta=np.abs(command(probe)-true)
    if not np.isfinite(delta).all() or delta.max()>1e-4:
        raise ValueError(f"Incorrect export, maximum error {delta.max()}")
    err=command(states)-original
    return command,dict(expression=str(expression),export_max=float(delta.max()),
                        action_rmse=float(np.sqrt(np.mean(err**2))),action_max=float(np.abs(err).max()))


def test_weeks(building,cfg,group,label,seed,budget,command,trace_dir=None):
    if group=="plant":
        days,duration=[12],2
    else:
        days=cfg["tests"][group]
        duration=2 if group=="pilot" else 7
    rows=[]
    for day in days:
        trace,m=episode(building,day,duration,command)
        if trace_dir is not None:
            write_csv(trace_dir/f"trace-{label}-{seed}-{day}.csv",trace)
        expected=np.arange(day*DAY+STEP,(day+duration)*DAY+STEP,STEP)
        np.testing.assert_array_equal(expected,[r["time_s"] for r in trace])
        if not np.isfinite(list(m.values())).all():
            raise ValueError(f"Nonfinite {label}, seed {seed}, day {day}")
        for key in ["underheating_kh","overheating_kh"]:
            m[key]=sum(r[key] for r in trace)
        weather=np.round([r["outdoor_c"] for r in trace],5).astype("<f8")
        rows.append(dict(group=group,controller=label,budget=budget,seed=seed,day=day,
                         weather=hashlib.sha256(weather.tobytes()).hexdigest(),**m))
    return rows


def groups_for(cfg,name,budget):
    if budget==64:
        return ["matrix"]
    if name.endswith("_LBFGS"):
        return ["pilot","weekly"]
    if budget==32:
        return ["pilot","weekly","additional","long"]
    return ["long","matrix"]


def run_job(job):
    folder,name,seed,budget,with_rule=job
    cfg=config(folder)
    torch.set_num_threads(1)
    building=Building()
    rows=[]
    try:
        if name=="controls":
            historical=config(folder.parent/cfg["weekly_protocol"])
            constant=best_constant(building,historical,folder)
            (folder/"constant.json").write_text(json.dumps(float(constant)))
            for group in [*cfg["tests"],"plant"]:
                controls=[("PI",None)]
                if group=="plant":
                    controls.extend((f"fixed_{v}",lambda x,v=v:v) for v in cfg["controls"]["pilot_open_loop"]["actions"])
                if group=="weekly":
                    controls.append(("constant",lambda x:constant))
                if group=="additional":
                    controls.append(("hold",lambda x:float((x[2]+1)/2)))
                for label,cmd in controls:
                    rows.extend(test_weeks(building,cfg,group,label,0,0,cmd))
        else:
            policy,n=policy_at(folder,name,seed,budget)
            groups=groups_for(cfg,name,budget)
            rule=None
            if with_rule:
                states=np.concatenate([evaluate(building,d,policy.command)[0] for d in [40,310]])
                with torch.no_grad():
                    original=(1+policy.actor(torch.from_numpy(states)).tanh().numpy())/2
                sym,_=policy_at(folder,name,seed,budget)
                convert(sym.actor,cfg["symbolic"])
                rule,details=formula_entry(sym.actor,states,original)
                details["episode"]=n
                (folder/f"formula-{name}-{budget}-{seed}.json").write_text(json.dumps(details))
                if budget==256:
                    slices=[]
                    for i in range(4):
                        x=np.tile(np.array([0.,0.,-.5,1.],dtype=np.float32),(65,1))
                        x[:,i]=np.linspace(-1,1,len(x))
                        with torch.no_grad():
                            actual=(1+policy.actor(torch.from_numpy(x)).tanh().numpy())/2
                        for t,a,b in zip(x[:,i],actual,np.broadcast_to(rule(x),actual.shape)):
                            slices.append(dict(feature=i,x=t,actor=a,formula=b))
                    write_csv(folder/f"response-{name}-{seed}.csv",slices)
            for group in groups:
                controls=[(name,policy.command)]
                if rule:
                    controls.append((name+"_rule",rule))
                if group=="weekly" and not name.endswith("_LBFGS"):
                    controls.append((name+"_fixed_room",partial(fixed_room,policy)))
                for label,cmd in controls:
                    keep_trace = (group=="matrix" and budget==256 and seed==11 and
                                  name in (cfg["reference"],"MLP"))
                    rows.extend(test_weeks(building,cfg,group,label,seed,budget,cmd,
                                           trace_dir=folder if keep_trace else None))
    finally:
        building.close()
    write_csv(folder/f"test-{name}-{budget}-{seed}.csv",rows)
    print("tested",name,budget,seed,flush=True)


@torch.no_grad()
def reshape_actor(policy, observations, refined_grid, directory):
    """Apply upstream prune/refine to the numerical actor before reward-only updates."""
    directory.mkdir(exist_ok=True)
    net=policy.actor.net
    before=[layer.out_dim for layer in net.act_fun]
    net.ckpt_path=str(directory)
    net.auto_save=False
    net.save_act=True
    net(observations)
    net=net.prune()
    net.auto_save=False
    net.save_act=True
    net(observations)
    live=torch.where(net.act_fun[1].mask.any(dim=1))[0].tolist()
    if len(live)<net.act_fun[1].in_dim and live:
        original=net(observations).clone()
        net=net.prune_node(active_neurons_id=[live])
        net.auto_save=False
        torch.testing.assert_close(original,net(observations))
    net.save_act=True
    net(observations)
    net=net.refine(refined_grid)
    net.auto_save=False
    net.save_act=False
    net.symbolic_enabled=False
    for p in net.symbolic_fun.parameters():
        p.requires_grad_(False)
    if not net(observations).isfinite().all():
        raise ValueError("Nonfinite pruned/refined actor")
    policy.actor.net=net
    return dict(width_before=before,width_after=[layer.out_dim for layer in net.act_fun],
                active_edges=[int(layer.mask.count_nonzero()) for layer in net.act_fun])


def continue_rl(job):
    folder,mode,seed=job
    cfg=config(folder)
    name="MLP" if mode=="MLP" else cfg["reference"]
    structural=mode in ("hidden","pruned")
    if structural:
        name=cfg["prune_refine"]["source"]
    policy,_=policy_at(folder,name,seed,256)
    if mode=="symbolic":
        convert(policy.actor,cfg["symbolic"])
        for layer in policy.actor.net.symbolic_fun:
            layer.affine.requires_grad_(True)
    # Start all three branches from the same seed-specific weather and exploration streams.
    building=Building()
    hist=[]
    best=None
    try:
        if mode=="pruned":
            states=np.concatenate([evaluate(building,d,policy.command)[0] for d in (8,34,48)])
            shape=reshape_actor(policy,torch.from_numpy(states),cfg["prune_refine"]["grid"],
                                folder/"checkpoints"/f"prune-{seed}")
            (folder/f"structural-{seed}.json").write_text(json.dumps(shape))
        rng=np.random.default_rng(10000+seed)
        initial=dict(episode=0, policy=policy.state_dict(),optimizer=torch.optim.Adam(policy.parameters(),lr=.003).state_dict(),
                     weather_rng=rng.bit_generator.state,torch_rng=torch.Generator().manual_seed(10000+seed).get_state())
        def factory():
            return deepcopy(policy.actor)
        # Discard pykan's cached forward tensors before copying a converted network.
        if mode!="MLP":
            policy.actor.net.cache_data=None
        for row,p,_,_ in training_checks(building,"MLP" if mode=="MLP" else "KAN",seed,cfg["continuation"]["episodes"],
                                         resume=initial,actor_factory=factory if mode!="MLP" else None):
            hist.append(row)
            if best is None or row["validation_penalty"]<best["score"]:
                best=dict(score=row["validation_penalty"],episode=row["episode"],policy=deepcopy(p.state_dict()))
        save_state(folder/"checkpoints"/f"continued-{mode}-{seed}.pt",best)
        policy.load_state_dict(best["policy"])
        cmd=policy.command
        if mode=="symbolic":
            states=np.concatenate([evaluate(building,d,policy.command)[0] for d in [40,310]])
            with torch.no_grad():
                target=(1+policy.actor(torch.from_numpy(states)).tanh().numpy())/2
            cmd,detail=formula_entry(policy.actor,states,target)
            detail["episode"]=best["episode"]
            (folder/f"formula-continued-288-{seed}.json").write_text(json.dumps(detail))
        write_csv(folder/f"continued-{mode}-{seed}.csv",hist)
        rows=test_weeks(building,cfg,"matrix","continued_"+mode,seed,288,cmd)
        if structural:
            states=np.concatenate([evaluate(building,d,policy.command)[0] for d in [40,310]])
            with torch.no_grad():
                target=(1+policy.actor(torch.from_numpy(states)).tanh().numpy())/2
            convert(policy.actor,cfg["symbolic"])
            rule,detail=formula_entry(policy.actor,states,target)
            detail["episode"]=best["episode"]
            (folder/f"formula-continued_{mode}-288-{seed}.json").write_text(json.dumps(detail))
            rows+=test_weeks(building,cfg,"matrix","continued_"+mode+"_rule",seed,288,rule)
        write_csv(folder/f"test-continued_{mode}-288-{seed}.csv",rows)
    finally:
        building.close()
    print("continued",mode,seed,flush=True)


def main(folder,workers,phase):
    import kan
    torch.set_num_threads(1)
    cfg=config(folder)
    seeds=cfg["seeds"]
    names=["MLP",cfg["reference"],"MLP_LBFGS",cfg["reference"]+"_LBFGS"]
    if phase=="early":
        jobs=[(folder,n,s,32,n.startswith("pykan")) for n in names for s in seeds]
        jobs.insert(0,(folder,"controls",0,0,False))
    elif phase=="screen":
        jobs=[(folder,n,s,64,False) for n in ["MLP",*cfg["variants"]] for s in seeds]
    elif phase=="final":
        jobs=[(folder,n,s,256,n!="MLP") for n in ["MLP",*finalists(folder)] for s in seeds]
    else:
        modes=["hidden","pruned"] if phase=="structure" else ["MLP","numeric","symbolic"]
        jobs=[(folder,n,s) for n in modes for s in seeds]
    with mp.get_context("fork").Pool(workers,maxtasksperchild=1) as pool:
        list(pool.imap_unordered(continue_rl if phase in ("continue","structure") else run_job,jobs))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("phase",choices=["early","screen","final","continue","structure"])
    p.add_argument("--workers",type=int,default=8)
    args=p.parse_args()
    main(args.folder,args.workers,args.phase)
