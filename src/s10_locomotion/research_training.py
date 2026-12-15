"""Read saved training logs and curriculum checkpoints without simulation."""
import argparse
import json
from pathlib import Path

import numpy as np

from .experiment_reports import _config, _load_scalars
from .research_analysis import save_figure, write_csv


def number(x):
    try:
        return float(x)
    except (ValueError,TypeError):
        return None


def run_report(run_dir, checkpoint, output, category="all"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir=Path(run_dir)
    out=Path(output)
    out.mkdir(parents=True,exist_ok=False)
    cfg=_config(run_dir/"params"/"env.yaml") if (run_dir/"params"/"env.yaml").is_file() else {}
    cmd=cfg.get("commands",{}).get("base_velocity",{})
    cap=cmd.get("capability",{})
    notes=[]
    try:
        scalars=_load_scalars(run_dir)
    except (ImportError,ValueError,OSError) as exc:
        scalars={}
        notes.append("Training scalars N/A: "+str(exc))
    tags=[k for k in scalars if (category in ("all","estimator") and k.endswith("velocity_mse"))
          or (category in ("all","curriculum") and k.startswith("Curriculum/"))]
    write_csv(out/"scalars.csv",[dict(tag=k,iteration=i,value=v) for k in tags for i,v,_ in scalars[k]])
    def curves(name,keys,thresholds=None):
        if not keys:
            notes.append(name+" N/A")
            return
        fig,ax=plt.subplots(figsize=(8,4))
        for k in keys:
            x,y=zip(*[(i,v) for i,v,_ in scalars[k]])
            ax.plot(x,y,label=k.removeprefix("Curriculum/"))
            if thresholds and k in thresholds and thresholds[k] is not None:
                ax.axhline(thresholds[k],linestyle=":",linewidth=.8)
        ax.set(xlabel="Iteration",title=name.replace("_"," ").title())
        ax.legend(fontsize=6,ncol=2)
        save_figure(fig,out,name)
        plt.close(fig)
    if category in ("all","estimator"):
        curves("estimator_mse",[k for k in tags if k.endswith("velocity_mse")])
    if category in ("all","curriculum"):
        for field in ("speed_stage","mastered_speed","unlocked_speed"):
            curves(field,[k for k in tags if k.endswith("/"+field)])
        curves("terrain_stage",[k for k in tags if k.endswith("_terrain_stage")])
        if str(cfg.get("stage1_revision"))=="15":
            notes.append("V15 unlocked_speed is preview history; actual sampled ceiling is speed_stage.")
        initial=cmd.get("initial_ranges")
        ranges=cmd.get("ranges",{})
        stages=number(cap.get("stages"))
        bounds=[ranges.get(k) for k in ("lin_vel_x","lin_vel_y","ang_vel_z")]
        if initial and all(x is not None for x in bounds) and stages:
            for axis,unit in enumerate(("m/s","m/s","rad/s")):
                fig,ax=plt.subplots(figsize=(8,4))
                found=False
                for k in tags:
                    if not k.endswith("/speed_stage"):
                        continue
                    group=k.split("/")[-2]
                    active=(group.startswith(("forward","backward")) if axis==0 else group.endswith("side") if axis==1
                            else ("turn" in group or "_" in group and not group.endswith("side")))
                    if not active:
                        continue
                    start=max(abs(float(v)) for v in initial[axis]);end=max(abs(float(v)) for v in bounds[axis])
                    ax.plot([i for i,_,_ in scalars[k]],[start+(end-start)*v/stages for _,v,_ in scalars[k]],label=group)
                    found=True
                if found:
                    ax.set(xlabel="Iteration",ylabel=f"Open ceiling ({unit})")
                    ax.legend(fontsize=7,ncol=2)
                    save_figure(fig,out,f"actual_open_limit_{axis}")
                plt.close(fig)
        else:
            notes.append("Open velocity ceiling N/A: missing saved stage/range configuration")
        for metric,param in (("instant_pass","tracking"),("cycle_pass","cycle"),("gait_pass","gait"),
                             ("survival","survival"),("progress","progress"),
                             ("opening_active_cycle","opening_cycle"),("opening_gait","opening_gait")):
            keys=[k for k in tags if k.endswith("/gate/"+metric)]
            thresholds={}
            for k in keys:
                val=cap.get(param)
                terrain=k.split("/")[-3]
                if isinstance(val,list):
                    order=("flat","rough","slope","slope_inv")
                    val=val[order.index(terrain)] if terrain in order and len(val)==4 else None
                if metric.startswith("opening_") and terrain!="flat":
                    val=None
                thresholds[k]=number(val)
            curves("gate_"+metric,keys,thresholds)
        if checkpoint is not None:
            # Load only a trusted, user-selected local checkpoint; PyTorch checkpoints can execute code.
            import torch
            from .task_curriculum import build_tasks
            ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
            state=(ck.get("infos") or {}).get("s10_curriculum",{})
            sampler=state.get("task_sampler",{})
            if "context_count" in sampler and cmd.get("bin_edges"):
                counts=sampler["context_count"].cpu().numpy()
                levels=int(cfg["scene"]["terrain"]["terrain_generator"]["num_rows"])
                tasks=build_tasks(bool(state["walking"]),len(cmd["bin_edges"])-1,levels)
                if len(tasks)!=counts.shape[-1]:
                    raise ValueError("Saved task table shape does not match the checkpoint")
                speed=counts.sum((1,2))
                terrains=[counts[:,:, [i for i,t in enumerate(tasks) if t.terrain==n]].sum() for n in range(4)]
                rows=[dict(dimension="speed_stage",label=i,completed_episodes=float(v)) for i,v in enumerate(speed)]
                rows += [dict(dimension="terrain",label=k,completed_episodes=float(v))
                         for k,v in zip(("flat","rough","slope","slope_inv"),terrains)]
                write_csv(out/"experience.csv",rows)
                for name,labels,values in (("speed_experience",list(range(len(speed))),speed),
                                           ("terrain_experience",("flat","rough","slope","slope_inv"),terrains)):
                    fig,ax=plt.subplots(figsize=(6,4))
                    ax.bar(labels,values)
                    ax.set(ylabel="Completed episodes",title=name.replace("_"," ").title())
                    save_figure(fig,out,name);plt.close(fig)
            else:
                notes.append("Exact experience distribution N/A (no context_count or task schema)")
        else:
            notes.append("Experience distribution N/A (no checkpoint supplied)")
    (out/"notes.json").write_text(json.dumps(notes,indent=2,ensure_ascii=False))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--category",choices=("all","estimator","curriculum"),default="all")
    a=p.parse_args()
    run_report(a.run,a.checkpoint,a.output,a.category)
