"""Offline research trace statistics and plotting. No simulation imports."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

AXES = ("X", "Y", "Yaw")
LEGS = ("FL", "FR", "HL", "HR")
RADIUS = 0.081


def valid_mask(arrays, case, i):
    time = arrays["research_time"]
    reset = np.asarray(arrays["done"][:, i], dtype=bool).reshape(len(time), -1).any(1)
    return (time < case["duration_s"] - 1e-8) & ~np.maximum.accumulate(reset)


def statistics(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0, rmse=None, mae=None, bias=None, p95=None)
    return dict(n=len(x), rmse=float(np.sqrt(np.mean(x*x))), mae=float(np.abs(x).mean()),
                bias=float(x.mean()), p95=float(np.percentile(np.abs(x),95)))


def observed_cycles(contact, mask, time):
    """Only complete, uninterrupted touchdown-to-touchdown cycles (>=2)."""
    contact = np.asarray(contact, bool)
    edges = np.flatnonzero(contact[1:] & ~contact[:-1] & mask[1:] & mask[:-1])+1
    periods, duties, stances, swings = [], [], [], []
    for a,b in zip(edges[:-1], edges[1:]):
        if not mask[a:b+1].all() or contact[a:b].all():
            continue
        dt = time[b]-time[a]
        if dt <= 0:
            continue
        stance = float(np.sum(np.diff(time[a:b+1])*contact[a:b]))
        periods.append(dt)
        duties.append(stance/dt)
        stances.append(stance)
        swings.append(dt-stance)
    if len(periods)<2:
        return dict(cycles=len(periods), frequency=None, duty=None, stance=None, swing=None)
    return dict(cycles=len(periods), frequency=float(1/np.mean(periods)), duty=float(np.mean(duties)),
                stance=float(np.mean(stances)), swing=float(np.mean(swings)))


def segments(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return zip(np.flatnonzero(edges==1), np.flatnonzero(edges==-1))


def terrain_measure(arrays, i):
    """Actual sampled ground gradient in world coordinates; rough span is only a proxy."""
    xy = arrays["research_foot_world"][:,i,:,:2]
    z = arrays["research_ground"][:,i]
    centered = xy-xy.mean(1,keepdims=True)
    dz = z-z.mean(1,keepdims=True)
    grad = (np.linalg.pinv(centered)@dz[...,None]).squeeze(-1)
    angle = np.degrees(np.arctan(grad[:,0]))
    good = (arrays["research_ground_valid"][:,i]>=0.9) & (np.linalg.matrix_rank(centered)==2)
    return angle, np.ptp(z,axis=1), good


def summarize_research(metadata, arrays):
    rows=[]
    t=arrays["research_time"]
    for i,case in enumerate(metadata["cases"]):
        valid=valid_mask(arrays,case,i)
        planned=t<case["duration_s"]-1e-8
        c=arrays.get("research_requested",arrays["research_command"])[:,i]
        v=arrays["research_velocity"][:,i]
        moving=np.any(np.abs(c)>1e-6,axis=1)
        row=dict(case, valid_samples=int(valid.sum()), planned_samples=int(planned.sum()),
                 survived=bool(np.array_equal(valid,planned)), first_reset_s=None)
        missing=planned & ~valid
        if missing.any():
            row["first_reset_s"]=float(t[missing][0]+metadata["dt"])
        row["tracking"]={}
        for k,axis in enumerate(AXES):
            for label,mask in (("active",moving & (np.abs(c[:,k])>1e-6)),("inactive",moving & (np.abs(c[:,k])<=1e-6))):
                row["tracking"][f"{axis}_{label}"]=statistics((v[:,k]-c[:,k])[valid & mask])
            m=valid & moving & (np.abs(c[:,k])>1e-6)
            row["tracking"][f"{axis}_mean_command"]=float(c[m,k].mean()) if m.any() else None
            row["tracking"][f"{axis}_mean_actual"]=float(v[m,k].mean()) if m.any() else None
        angle,span,ground_good=terrain_measure(arrays,i)
        exposed=valid & ground_good
        row["terrain_observed"]={
            "valid_samples":int(exposed.sum()),
            "mean_slope_deg":float(angle[exposed].mean()) if exposed.any() else None,
            "mean_ground_span_m":float(span[exposed].mean()) if exposed.any() else None,
            "matching_slope_fraction":float((np.abs(angle[exposed]-case["angle"])<2).mean())
                if exposed.any() and case["terrain"]=="slope" else None}
        row["estimator"]={}
        if "research_estimate" in arrays and "research_truth" in arrays:
            err=arrays["research_estimate"][:,i]-arrays["research_truth"][:,i]
            for k,axis in enumerate(("X","Y","Z")):
                row["estimator"][axis]=statistics(err[valid,k])
        row["standing"]=[]
        # A stop after motion begins at actual zero request, not an arbitrary fixed window.
        for a,b in segments(~moving & planned):
            if b-a<2 or not valid[a]:
                continue
            m=valid[a:b]
            p=arrays["research_root_position"][a:b,i,:2][m]
            displacement=np.linalg.norm(p-p[0],axis=1)
            wheel=arrays["research_wheel_speed"][a:b,i][m]*RADIUS
            q=arrays["research_joint_error"][a:b,i][m]
            row["standing"].append(dict(start_s=float(t[a]), end_s=float(t[b-1]),
                n=int(m.sum()), complete=bool(m.all()),
                mean_speed_mps=float(np.linalg.norm(v[a:b,:2][m],axis=1).mean()),
                final_displacement_m=float(displacement[-1]) if m.all() else None,
                max_displacement_m=float(displacement.max()), wheel_rms_mps=float(np.sqrt(np.mean(wheel**2))),
                joint_rms_rad=float(np.sqrt(np.mean(q**2)))))
        if case["profile"]=="step" and np.linalg.norm(case["command"][:2])==0 and abs(case["command"][2])>0:
            m=valid & moving
            p=arrays["research_root_position"][m,i,:2]
            row["turn_drift_m"]=float(np.linalg.norm(p[-1]-p[0])) if len(p) and row["survived"] else None
        row["gait"]={}
        if "gait" in case["categories"]:
            m=valid & moving
            for j,leg in enumerate(LEGS):
                g=observed_cycles(arrays["research_contact"][:,i,j],m,t)
                swing=m & ~arrays["research_contact"][:,i,j].astype(bool) & ground_good
                g["swing_height_p95_m"]=float(np.percentile(arrays["research_clearance"][swing,i,j],95)) if swing.any() else None
                row["gait"][leg]=g
            if m.any():
                for key in ("gait_frequency_hz","gait_duty"):
                    if key in arrays:
                        row["gait"][key]=float(arrays[key][m,i].mean())
        rows.append(row)
    return rows


def read_result(path):
    path=Path(path)
    meta=json.loads((path/"metadata.json").read_text())
    if meta.get("status")!="completed" or meta.get("schema")!="s10_research_1":
        raise ValueError(f"Not a completed research suite: {path}")
    with np.load(path/"trace.npz",allow_pickle=False) as data:
        arrays={k:data[k] for k in data.files}
    return meta,arrays,summarize_research(meta,arrays)


def case_key(c):
    return (c["name"],tuple(c["command"]),c["terrain"],c["angle"],c["amplitude"],c["profile"],c["duration_s"],c["push_s"],c["push_delta_mps"])


def flatten(obj,prefix=""):
    for k,v in obj.items():
        name=f"{prefix}/{k}" if prefix else k
        if isinstance(v,dict):
            yield from flatten(v,name)
        elif isinstance(v,(int,float,bool)) or v is None:
            yield name,v


def write_csv(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("x",newline="",encoding="utf-8") as f:
        if fields:
            w=csv.DictWriter(f,fields)
            w.writeheader()
            w.writerows(rows)


def save_figure(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/(name+".png"),dpi=300,facecolor="white")
    fig.savefig(out/(name+".pdf"),facecolor="white")


def plot_results(paths,output,category="all",detail=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.grid":True,
                         "grid.alpha":0.2,"lines.linewidth":1.4,"figure.facecolor":"white"})
    results=[read_result(p) for p in paths]
    out=Path(output)
    base=results[0][0]
    for meta,_,_ in results[1:]:
        for field in ("cases","seed","randomized","conditions"):
            if meta[field]!=base[field]:
                raise ValueError(f"Comparison condition differs: {field}")
        if meta["task"].rsplit("-",1)[-1]!=base["task"].rsplit("-",1)[-1]:
            raise ValueError("Drive and Walk cannot be pooled")
    out.mkdir(parents=True,exist_ok=False)
    labels=[f"V{m['revision']} #{i+1}" for i,(m,_,_) in enumerate(results)]
    colors=plt.get_cmap("tab10").colors
    (out/"comparison_metadata.json").write_text(json.dumps([m for m,_,_ in results],indent=2))
    flat=[]
    for label,(meta,arr,rows) in zip(labels,results):
        for row in rows:
            identity={k:row[k] for k in ("name","terrain","angle","amplitude","repeat","profile")}
            identity["command"]=str(row["command"])
            common=dict(model=label,**identity)
            flat.append(dict(common,**dict(flatten(row))))
            for j,stop in enumerate(row["standing"]):
                flat.append(dict(common,segment=j,**{"standing/"+k:v for k,v in stop.items()}))
    write_csv(out/"trials.csv",flat)
    (out/"availability.json").write_text(json.dumps({
        label: {"estimator": "available" if "research_estimate" in a else "N/A",
                "gait": "available" if m["task"].endswith("Walk") else "N/A"}
        for label,(m,a,_) in zip(labels,results)},indent=2))
    grouped=defaultdict(list)
    for label,(_,_,rows) in zip(labels,results):
        for row in rows:
            key=case_key(row)
            for metric,value in flatten(row):
                if metric not in ("repeat","angle","amplitude","duration_s","push_s","push_delta_mps"):
                    grouped[(label,str(key),metric)].append(value)
            for j,s in enumerate(row["standing"]):
                for metric,value in flatten(s):
                    grouped[(label,str(key),f"standing/{j}/{metric}")].append(value)
    agg=[]
    for (label,key,metric),vals in grouped.items():
        ok=[float(v) for v in vals if isinstance(v,(int,float,bool)) and np.isfinite(v)]
        agg.append(dict(model=label,case=key,metric=metric,repeats=len(vals),valid_repeats=len(ok),
                        mean=float(np.mean(ok)) if ok else None,std=float(np.std(ok,ddof=1)) if len(ok)>1 else None))
    write_csv(out/"summary.csv",agg)
    keys=list(dict.fromkeys(case_key(c) for c in base["cases"]))
    def line(ax,a,meta,ids,key,k,label,color,absolute=False):
        if key not in a:
            return
        ts=a["research_time"]
        y=np.stack([np.where(valid_mask(a,meta["cases"][i],i),a[key][:,i,k],np.nan) for i in ids])
        if absolute:
            y=np.abs(y)
        n=np.isfinite(y).sum(0)
        mean=np.nansum(y,axis=0)/np.maximum(n,1)
        mean[n==0]=np.nan
        sd=np.sqrt(np.nansum((y-mean)**2,axis=0)/np.maximum(n-1,1))
        sd[n<2]=np.nan
        ax.plot(ts,mean,label=label,color=color)
        ax.fill_between(ts,mean-sd,mean+sd,color=color,alpha=.13)
    for idx,key in enumerate(keys):
        name,command,terrain,angle,amp,profile,duration,push_s,_=key
        ids=[i for i,c in enumerate(base["cases"]) if case_key(c)==key]
        tags=base["cases"][ids[0]]["categories"]
        if not detail and terrain!="flat":
            continue
        if not detail and name in ("forward","backward") and abs(command[0]) not in (0.5,0.8):
            continue
        if not detail and name=="left_turn" and abs(command[2])<=0.3:
            continue
        if not detail and name not in ("forward","left_turn","transition","continuous","stop","stop_push","forward_stop","turn_stop","long_stop"):
            continue
        suffix=f"{idx:03d}_{name}"
        for kind,fields,axis_names,units in (
            ("tracking",("research_requested","research_velocity"),AXES,("m/s","m/s","rad/s")),
            ("estimator",("research_truth","research_estimate"),("X","Y","Z"),("m/s",)*3),
            ("standing",("research_root_position","research_wheel_speed","research_joint_error"),(),()),
        ):
            if category not in ("all",kind) or kind not in tags:
                continue
            if kind=="standing":
                fig,axes=plt.subplots(5,1,figsize=(8,10),sharex=True)
                for j,(m,a,_) in enumerate(results):
                    col=colors[j%len(colors)]
                    # Each trial's own first position; the final stop displacement is in CSV.
                    a=dict(a)
                    pos=a["research_root_position"][...,:2]
                    d=np.full(pos.shape[:2],np.nan)
                    for i in ids:
                        valid=valid_mask(a,m["cases"][i],i)
                        stop=~np.any(np.abs(a.get("research_requested",a["research_command"])[:,i])>1e-6,axis=1)
                        for lo,hi in segments(stop & valid):
                            d[lo:hi,i]=np.linalg.norm(pos[lo:hi,i]-pos[lo,i],axis=-1)
                    a["body_displacement"]=d[...,None]
                    a["body_speed"]=np.linalg.norm(a["research_velocity"][...,:2],axis=-1)[...,None]
                    a["joint_rms"]=np.sqrt(np.mean(a["research_joint_error"]**2,axis=-1))[...,None]
                    a["wheel_rms"]=np.sqrt(np.mean(a["research_wheel_speed"]**2,axis=-1))[...,None]*RADIUS
                    line(axes[0],a,m,ids,"body_speed",0,labels[j],col)
                    line(axes[1],a,m,ids,"research_velocity",2,labels[j],col)
                    line(axes[2],a,m,ids,"body_displacement",0,labels[j],col)
                    line(axes[3],a,m,ids,"wheel_rms",0,labels[j],col)
                    line(axes[4],a,m,ids,"joint_rms",0,labels[j],col)
                for ax,y in zip(axes,("Speed (m/s)","Yaw (rad/s)","Displacement (m)","Wheel RMS (m/s)","Joint RMS (rad)")):
                    ax.set_ylabel(y)
            else:
                if kind=="estimator" and not any(fields[1] in a for _,a,_ in results):
                    continue
                fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
                for j,(m,a,_) in enumerate(results):
                    if fields[1] not in a:
                        continue
                    for k,ax in enumerate(axes):
                        if kind=="tracking" and j==0:
                            line(ax,a,m,ids,fields[0] if fields[0] in a else "research_command",k,"Command","black")
                        if kind=="estimator":
                            line(ax,a,m,ids,fields[0],k,labels[j]+" truth",colors[(j+4)%len(colors)])
                        line(ax,a,m,ids,fields[1],k,labels[j]+(" estimated" if kind=="estimator" else ""),colors[j%len(colors)])
                        ax.set_ylabel(f"{axis_names[k]} ({units[k]})")
            axes[0].set_title(f"{kind.title()}: {name}, {terrain} {angle:g} deg")
            axes[0].legend(fontsize=8)
            axes[-1].set_xlabel("Time (s)")
            axes[-1].set_xlim(0,duration)
            for ax in axes:
                if push_s is not None:
                    ax.axvline(push_s,color="gray",linestyle=":")
            save_figure(fig,out,kind+"_"+suffix)
            plt.close(fig)
        if "standing" in tags and category in ("all","standing"):
            for field,names,unit in (("research_wheel_speed",LEGS,"rad/s"),
                ("research_width",("Front","Rear"),"m"),("research_angles",("Roll","Pitch"),"deg"),
                ("research_height",("Height",),"m")):
                fig,axes=plt.subplots(len(names),1,figsize=(7,2.3*len(names)),sharex=True,squeeze=False)
                for j,(m,a,_) in enumerate(results):
                    a=dict(a)
                    if a[field].ndim==2:
                        a[field]=a[field][...,None]
                    for k,label in enumerate(names):
                        ax=axes[k,0]
                        line(ax,a,m,ids,field,k,labels[j],colors[j%len(colors)])
                        ax.set_ylabel(f"{label} ({unit})")
                        if push_s is not None:
                            ax.axvline(push_s,color="gray",linestyle=":")
                axes[0,0].legend(fontsize=8)
                axes[-1,0].set_xlabel("Time (s)")
                axes[-1,0].set_xlim(0,duration)
                save_figure(fig,out,f"standing_{field}_{suffix}")
                plt.close(fig)
        if "gait" in tags and category in ("all","gait"):
            for j,(m,a,_) in enumerate(results):
                fig,axes=plt.subplots(4,1,figsize=(8,8),sharex=True)
                ts=a["research_time"]
                i=ids[0]
                valid=valid_mask(a,m["cases"][i],i)
                for k,leg in enumerate(LEGS):
                    axes[0].step(ts,np.where(valid,a["research_contact"][:,i,k]+k*1.4,np.nan),where="post",label=leg)
                    axes[1].plot(ts,np.where(valid,a["research_clearance"][:,i,k],np.nan),label=leg)
                axes[0].set_yticks(np.arange(4)*1.4,LEGS)
                axes[0].set_ylabel("Contact")
                axes[1].set_ylabel("Clearance (m)")
                if "gait_frequency_hz" in a:
                    axes[2].plot(ts,np.where(valid,a["gait_frequency_hz"][:,i],np.nan),label="Frequency")
                axes[2].set_ylabel("Frequency (Hz)")
                if "gait_duty" in a:
                    axes[3].plot(ts,np.where(valid,a["gait_duty"][:,i],np.nan))
                axes[3].set_ylabel("Duty factor")
                axes[3].set_xlabel("Time (s)")
                axes[0].set_title(labels[j]+" / "+name+" / repeat 0")
                save_figure(fig,out,f"gait_{suffix}_{j}")
                plt.close(fig)
                fig,ax=plt.subplots(figsize=(6,4))
                for k,leg in enumerate(LEGS):
                    foot=a["research_foot_body"][valid,i,k]
                    ax.plot(foot[:,0],foot[:,2],label=leg,alpha=.8)
                ax.set(xlabel="Body X (m)",ylabel="Body Z (m)",title=labels[j]+" wheel-center trajectories")
                ax.legend()
                save_figure(fig,out,f"foot_{suffix}_{j}")
                plt.close(fig)
    # Per-condition, per-axis RMSE, not a combined linear/angular norm.
    for kind,axes_names,metrics in (("tracking",AXES,("active","inactive")),("estimator",("X","Y","Z"),("",))):
        if category not in ("all",kind):
            continue
        for axis in axes_names:
            for mode in metrics:
                fig,ax=plt.subplots(figsize=(max(7,len(keys)*.29),4))
                found=False
                for j,(_,_,rows) in enumerate(results):
                    means=[]; errors=[]
                    for key in keys:
                        vals=[r[kind].get(axis+("_"+mode if mode else ""),{}).get("rmse") for r in rows if case_key(r)==key]
                        vals=[v for v in vals if v is not None]
                        means.append(np.mean(vals) if vals else np.nan)
                        errors.append(np.std(vals,ddof=1) if len(vals)>1 else 0)
                    if np.isfinite(means).any():
                        found=True
                        ax.errorbar(np.arange(len(keys)),means,yerr=errors,fmt="o",ms=3,label=labels[j],color=colors[j%len(colors)])
                if found:
                    ax.set_xticks(np.arange(len(keys)),[f"{k[0]} {k[2]} {k[3]:g}° {k[1]}" for k in keys],rotation=90,fontsize=6)
                    ax.set_ylabel("RMSE ("+("rad/s" if axis=="Yaw" else "m/s")+")")
                    ax.set_title(f"{kind.title()} {axis} {mode}")
                    ax.legend()
                    save_figure(fig,out,f"{kind}_{axis}_{mode}_rmse")
                plt.close(fig)
    plot_overviews(results,labels,colors,out,category,plt)
    return out


def plot_overviews(results, labels, colors, out, category, plt):
    """Compact aggregate charts. Each trial contributes one statistic to its group."""
    if category in ("all","tracking"):
        for k,axis in enumerate(AXES):
            fig,ax=plt.subplots(figsize=(6,4))
            for j,(_,_,rows) in enumerate(results):
                buckets=defaultdict(list)
                for r in rows:
                    cmd=r["command"]
                    if r["terrain"]=="flat" and r["profile"]=="step" and cmd[k]!=0 and sum(x!=0 for x in cmd)==1:
                        value=r["tracking"][axis+"_mean_actual"]
                        if value is not None:
                            buckets[cmd[k]].append(value)
                if buckets:
                    xs=sorted(buckets)
                    ax.errorbar(xs,[np.mean(buckets[x]) for x in xs],
                                yerr=[np.std(buckets[x],ddof=1) if len(buckets[x])>1 else 0 for x in xs],
                                marker="o",label=labels[j],color=colors[j%len(colors)])
            if ax.has_data():
                lo,hi=ax.get_xlim()
                ax.plot([lo,hi],[lo,hi],"k--",label="Ideal")
                unit="rad/s" if axis=="Yaw" else "m/s"
                ax.set(xlabel=f"Command {axis} ({unit})",ylabel=f"Actual {axis} ({unit})")
                ax.legend()
                save_figure(fig,out,f"mean_tracking_{axis}")
            plt.close(fig)
    for kind,axis_names in (("tracking",AXES),("estimator",("X","Y","Z"))):
        if category not in ("all",kind):
            continue
        for grouping in (("terrain",) if kind=="tracking" else ("terrain","command","speed")):
            for axis in axis_names:
                modes=("active","inactive") if kind=="tracking" else ("",)
                for mode in modes:
                    model_buckets=[]
                    for _,_,rows in results:
                        buckets=defaultdict(list)
                        for r in rows:
                            if grouping=="terrain":
                                group=(r["terrain"],r["angle"],r["amplitude"])
                            elif grouping=="command":
                                group=r["name"]
                            else:
                                group=round(float(np.linalg.norm(r["command"][:2])),3)
                            v=r[kind].get(axis+("_"+mode if mode else ""),{}).get("rmse")
                            if v is not None:
                                buckets[group].append(v)
                        model_buckets.append(buckets)
                    groups=sorted(set().union(*(set(b) for b in model_buckets)))
                    if not groups:
                        continue
                    fig,ax=plt.subplots(figsize=(max(6,len(groups)*.55),4))
                    for j,buckets in enumerate(model_buckets):
                        x=[];means=[];sd=[]
                        for i,g in enumerate(groups):
                            v=buckets.get(g,[])
                            if v:
                                x.append(i);means.append(np.mean(v));sd.append(np.std(v,ddof=1) if len(v)>1 else 0)
                        if x:
                            ax.errorbar(x,means,yerr=sd,fmt="o",color=colors[j%len(colors)],label=labels[j])
                    ax.set_xticks(range(len(groups)),[str(g) for g in groups],rotation=70,ha="right")
                    ax.set(ylabel="RMSE ("+("rad/s" if axis=="Yaw" else "m/s")+")",
                           title=f"{kind.title()} {axis} {mode} by {grouping}")
                    ax.legend()
                    save_figure(fig,out,f"{kind}_{grouping}_{axis}_{mode}")
                    plt.close(fig)
    if category in ("all","gait") and results[0][0]["task"].endswith("Walk"):
        specs=(("Frequency","gait_frequency_hz","frequency","Hz"),
               ("Duty factor","gait_duty","duty",""),
               ("Stance time",None,"stance","s"),("Swing time",None,"swing","s"))
        for title,key,observed,unit in specs:
            fig,ax=plt.subplots(figsize=(7,4))
            for j,(_,_,rows) in enumerate(results):
                scheduled=defaultdict(list); measured=defaultdict(list)
                for r in rows:
                    if r["terrain"]!="flat" or r["name"]!="forward" or r["profile"]!="step" or not r["gait"]:
                        continue
                    g=r["gait"];speed=r["command"][0]
                    f=g.get("gait_frequency_hz");d=g.get("gait_duty")
                    target=g.get(key) if key else ((d if observed=="stance" else 1-d)/f if f and d is not None else None)
                    if target is not None:
                        scheduled[speed].append(target)
                    actual=[g[leg][observed] for leg in LEGS if g[leg][observed] is not None]
                    if actual:
                        measured[speed].append(float(np.mean(actual)))
                for data,style,desc in ((scheduled,"o-","Scheduled"),(measured,"s--","Observed")):
                    if data:
                        x=sorted(data)
                        ax.errorbar(x,[np.mean(data[v]) for v in x],yerr=[np.std(data[v],ddof=1) if len(data[v])>1 else 0 for v in x],
                                    fmt=style,color=colors[j%len(colors)],label=labels[j]+" "+desc)
            if ax.has_data():
                ax.set(xlabel="Forward command (m/s)",ylabel=title+(" ("+unit+")" if unit else ""))
                ax.legend()
                save_figure(fig,out,"gait_"+observed+"_speed")
            plt.close(fig)
        # Reuse the actual scheduler and original nominal URDF; absence of assets is N/A.
        notes=[]
        fig,ax=plt.subplots(figsize=(7,4))
        speed=np.linspace(.05,1.,100)
        ax.plot(speed,speed*.6/2,"k--",label="Fixed 2 Hz / 0.6")
        for j,(m,_,_) in enumerate(results):
            try:
                import torch
                from s10_locomotion.assets.stage1_model import nominal_wheel_xy
                from s10_locomotion.tasks.locomotion.config.s10.stage1.gait_scheduler import constrained_gait
                # Evaluator stores the exact scheduler profile and nominal XY, not training defaults.
                profile=m.get("scheduler_profile")
                if profile is None:
                    continue
                cmd=torch.zeros(len(speed),3);cmd[:,0]=torch.tensor(speed,dtype=cmd.dtype)
                nominal=cmd.new_tensor(m.get("nominal_wheel_xy") or nominal_wheel_xy())
                f,d,feasible=constrained_gait(cmd,nominal,profile)
                length=speed*d.cpu().numpy()/f.cpu().numpy()
                ax.plot(speed,length,color=colors[j%len(colors)],label=labels[j]+" variable")
                ax.scatter(speed[~feasible.cpu().numpy()],length[~feasible.cpu().numpy()],marker="x",color=colors[j%len(colors)])
            except (ImportError,OSError,ValueError,RuntimeError) as exc:
                notes.append(labels[j]+": "+str(exc))
        ax.set(xlabel="Forward command (m/s)",ylabel="Theoretical stance travel (m)",title="Kinematic estimate, not measured foot travel")
        ax.legend()
        save_figure(fig,out,"gait_theoretical_stance_travel")
        plt.close(fig)
        if notes:
            (out/"theoretical_unavailable.txt").write_text("\n".join(notes))


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("results",nargs="+",type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--category",choices=("all","tracking","estimator","gait","standing"),default="all")
    p.add_argument("--detail",action="store_true")
    args=p.parse_args(argv)
    print(plot_results(args.results,args.output,args.category,args.detail))
