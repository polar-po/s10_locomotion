import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent

def read(name):
 p=R/name;return np.load(p/'trace.npz'),json.loads((p/'metadata.json').read_text())['cases']
e={}
fig,ax=plt.subplots(1,2,figsize=(10,4))
for axis,mode in zip(ax,('drive','walk')):
 e[mode+'_speed']=[]
 for version,name in ((5,mode+'_v5_speed'),(15,'drive_speed_longplane' if mode=='drive' else 'walk_speed')):
  z,cs=read(name);x=[];y=[]
  for j,c in enumerate(cs):
   if c['arm']!='policy' or c['command'][0]<=0:continue
   m=(z['t'][:,j]>=8)&(z['t'][:,j]<18)
   actual=float(z['heading_vel'][m,j,0].mean());x.append(c['command'][0]);y.append(actual)
   e[mode+'_speed'].append(dict(version=version,command=c['command'][0],actual=actual,window_s=[8,18],failures_in_window=int(z['done'][m,j].sum())))
  axis.plot(x,y,'o-',label=f'v{version}')
 axis.plot([0,max(x)],[0,max(x)],'k:',label='command');axis.set(xlabel='Command [m/s]',ylabel='Actual vx [m/s]',title=mode.capitalize());axis.grid(alpha=.2);axis.legend()
fig.tight_layout();fig.savefig(R/'speed_comparison.png',dpi=160);plt.close(fig)
z,cs=read('slope_settled');e['slope_settled']=[]
for j,c in enumerate(cs):
 t=z['t'][:,j];m=t>=25;idx=np.where(m)[0];delta=z['position'][idx[-1],j]-z['position'][idx[0],j];theta=np.deg2rad(c['angle']);direction=np.array([np.cos(theta),0,np.sin(theta)])
 distance=(z['position'][-1,j]-z['position'][np.searchsorted(t,2),j])@direction
 e['slope_settled'].append(dict(c,along_slope_speed_last10=float(abs(delta@direction/(t[idx[-1]]-t[idx[0]]))),distance_2_35_s=float(abs(distance)),failures=int(z['done'][:,j].sum())))
fig,ax=plt.subplots(figsize=(8,4))
for arm,offset in (('policy',-.17),('pd',.17)):
 vals=[]
 for angle in (0,5,10,15):vals.append(np.mean([r['along_slope_speed_last10'] for r in e['slope_settled'] if abs(r['angle'])==angle and r['arm']==arm]))
 ax.bar(np.arange(4)+offset,vals,width=.32,label=arm)
ax.set(xticks=np.arange(4),xticklabels=['0','5','10','15'],xlabel='Absolute incline [deg]; average of both directions',ylabel='Downhill speed [m/s]',title='Zero command: policy vs nominal pose PD (2 s PD settling)');ax.legend();ax.grid(axis='y',alpha=.2);fig.tight_layout();fig.savefig(R/'slope_comparison.png',dpi=160);plt.close(fig)
s=np.load(R/'compact_capturelate/substeps.npz')['trace'][:,0];tail=s[-1000:];e['fl_oscillation']=dict(dt_s=.005,sampling_hz=200,approx_oscillation_hz=100,qd_mean=tail[:,:,0].mean(0).tolist(),qd_min=tail[:,:,0].min(0).tolist(),qd_max=tail[:,:,0].max(0).tolist(),fl_torque_min=float(tail[:,0,2].min()),fl_torque_max=float(tail[:,0,2].max()))
fig,ax=plt.subplots(2,1,figsize=(9,5),sharex=True);i=2800;n=25;t=20+np.arange(i,i+n)*.005
ax[0].plot(t,s[i:i+n,0,0],'.-',label='FL: every physics step (200 Hz)');ax[0].plot(t[::4],s[i:i+n:4,0,0],'o',ms=8,fillstyle='none',label='50 Hz sampled phase');ax[0].plot(t,s[i:i+n,0,1],'--',label='target');ax[0].set(ylabel='Wheel velocity [rad/s]',title='FL alternates sign inside one policy frame');ax[0].legend(fontsize=8)
ax[1].plot(t,s[i:i+n,0,2],'.-',label='requested torque');ax[1].set(xlabel='Simulation time [s]',ylabel='Torque [Nm]');ax[1].legend();fig.tight_layout();fig.savefig(R/'fl_oscillation.png',dpi=170);plt.close(fig)
# Original user trace: estimator error is windowed, not accumulated.
orig=R.parent/'play_control/2026-12-15_10-59-56_145605/trace.csv'
with orig.open() as f:rows=list(csv.DictReader(f))
e['original_stop']=[]
for lo,hi in ((1.5,4.5),(18.02,23.02),(28.02,33.02),(42.02,47.02)):
 a=[r for r in rows if lo<=float(r['time_before_s'])<hi];truth=np.array([float(r['body_true_vx']) for r in a]);estimate=np.array([float(r['body_estimate_vx']) for r in a]);e['original_stop'].append(dict(window_s=[lo,hi],true_vx=float(truth.mean()),estimated_vx=float(estimate.mean()),rmse=float(np.sqrt(np.mean((truth-estimate)**2)))))
# Reward contributions are weighted rates before multiplication by dt.
z,cs=read('drive_gain');names=json.loads((R/'drive_gain/reward_names.json').read_text());e['drive_gain']=[]
for j,c in enumerate(cs):
 m=z['t'][:,j]>=12;v=z['reward_terms'][m,j].mean(0);e['drive_gain'].append(dict(c,vx=float(z['heading_vel'][m,j,0].mean()),reward_rate=float(v.sum()),negative_terms=float(v[v<0].sum()),tracking=float(v[names.index('track_lin_vel_xy_exp')])))
z,cs=read('walk_shape');e['walk_shape']=[]
for j,c in enumerate(cs):
 m=z['t'][:,j]>=25;e['walk_shape'].append(dict(c,width=z['track_width'][m,j].mean(0).tolist(),q=z['q'][m,j].mean(0).tolist(),qtarget=z['qtarget'][m,j].mean(0).tolist(),reward_rate=float(z['reward_terms'][m,j].mean(0).sum()),estimator_rmse=np.sqrt(((z['truth'][m,j]-z['estimate'][m,j])**2).mean(0)).tolist()))
(R/'evidence.json').write_text(json.dumps(e,indent=2));print('saved evidence.json and 3 figures')
for angle in (0,5,10,15):
 print('slope',angle,[(arm,round(np.mean([r['along_slope_speed_last10'] for r in e['slope_settled'] if abs(r['angle'])==angle and r['arm']==arm]),5)) for arm in ('policy','pd')])
