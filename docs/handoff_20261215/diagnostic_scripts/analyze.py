import sys,json
from pathlib import Path
import numpy as np
for arg in sys.argv[1:]:
 p=Path(arg);z=np.load(p/'trace.npz');meta=json.loads((p/'metadata.json').read_text());cases=meta['cases'];out=[]
 for j,c in enumerate(cases):
  t=z['t'][:,j];end=t.max();last=(t>=max(end-10,10));move=(t>=4)&(t<min(end,8));initial=(t>=1)&(t<2);stop=(t>=max(end-10,10));start2=np.searchsorted(t,2);theta=np.deg2rad(c['angle']);direction=np.array([np.cos(theta),0,np.sin(theta)])
  row=dict(c,done_count=int(z['done'][:,j].sum()),v_last=z['heading_vel'][last,j].mean(0).tolist(),yaw_last=float(z['yaw'][last,j].mean()),v_move=z['heading_vel'][move,j].mean(0).tolist(),estimate_last=z['estimate'][last,j].mean(0).tolist(),truth_last=z['truth'][last,j].mean(0).tolist(),rmse_last=np.sqrt(((z['estimate'][last,j]-z['truth'][last,j])**2).mean(0)).tolist(),tilt_last_deg=np.rad2deg(z['tilt'][last,j].mean(0)).tolist(),displacement_2_end_m=float((z['position'][-1,j]-z['position'][start2,j])@direction),displacement_last10_m=float((z['position'][-1,j]-z['position'][np.where(last)[0][0],j])@direction),width_last=z['track_width'][last,j].mean(0).tolist(),wheel_last=z['wheel_qd'][last,j].mean(0).tolist(),target_last=z['wtarget'][last,j].mean(0).tolist(),torque_last=z['computed'][last,j].mean(0).tolist(),hook_qd_last=z['input_qd'][last,j].mean(0).tolist(),hook_target_last=z['input_targetqd'][last,j].mean(0).tolist(),hook_torque_last=z['input_torque'][last,j].mean(0).tolist(),kp=z['input_kp'][-1,j].tolist(),kd=z['input_kd'][-1,j].tolist(),q_last=z['q'][last,j].mean(0).tolist(),qtarget_last=z['qtarget'][last,j].mean(0).tolist(),reward_terms_last=z['reward_terms'][last,j].mean(0).tolist())
  row['direct_pd_residual']=float(np.abs(z['input_torque'][:,j]-(z['input_kp'][:,j]*(z['input_targetq'][:,j]-z['input_q'][:,j])+z['input_kd'][:,j]*(z['input_targetqd'][:,j]-z['input_qd'][:,j]))).max())
  row['scatter_residual']=float(np.abs(z['computed'][:,j]-z['input_torque'][:,j]).max())
  out.append(row)
 (p/'summary.json').write_text(json.dumps(out,indent=2))
 print('\n',p)
 for r in out: print(r['angle'],r['command'],r['arm'],'done',r['done_count'],'v',np.round(r['v_last'],4),'yaw',round(r['yaw_last'],4),'disp',round(r['displacement_2_end_m'],4),'rmse',np.round(r['rmse_last'],4),'w',np.round(r['wheel_last'],3),'PDres',round(r['direct_pd_residual'],5),'scatterres',round(r['scatter_residual'],5))
