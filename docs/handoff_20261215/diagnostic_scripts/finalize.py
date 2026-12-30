import hashlib,json,subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path(__file__).resolve().parent
p=r/'report.md';text=p.read_text().replace('약 0.0235와 0.0397m/s','약 0.0233와 0.0399m/s')
needle='따라서 발진을 추정기 신경망이나 정책이 매번 방향을 바꾸어서 생기는 현상으로 설명할 수 없다.'
text=text.replace(needle,'추가 복구 검사(`batch_fault_release/recovery_summary.json`)에서는 발진 감지 후 14초 행동 고정, 17초 damping 절반, 18초부터 정책 제어 복귀를 수행했다. 발진이 재현된 한 환경에서 실제 정지 vx는 개입 전 0.0493 → 복귀 후 0.00104m/s, 추정 RMSE는 0.01345 → 0.00596m/s였다. 추정기 가중치는 변경하지 않았다. 잔여 추정 편향은 남아 있으므로 추정기 문제가 전혀 없다는 뜻은 아니다.\n\n'+needle)
p.write_text(text)
p=r/'batch_fault_release';ev=json.loads((p/'interventions.json').read_text());j=next(x['env'] for x in ev if x['event']=='freeze_action');z=np.load(p/'trace.npz');s=np.load(p/'substeps.npz')['trace'][:,j,0,0];t=12+np.arange(len(s))*.005
fig,ax=plt.subplots(2,1,figsize=(10,6),sharex=True)
ax[0].plot(t,s,lw=.6,alpha=.7);ax[0].set(ylabel='FL velocity [rad/s]',title='Causal intervention: action held, damping reduced, policy resumed')
ax[1].plot(z['t'][:,j],z['truth'][:,j,0],label='actual vx');ax[1].plot(z['t'][:,j],z['estimate'][:,j,0],label='estimated vx');ax[1].set(xlabel='Simulation time [s]',ylabel='Body velocity [m/s]',xlim=(12,30));ax[1].legend()
for a in ax:
 for at,label in ((14,'hold action'),(17,'halve wheel damping'),(18,'resume policy')):a.axvline(at,color='k',ls=':',lw=1)
 a.grid(alpha=.2)
ax[0].text(14.1,19,'hold',fontsize=8);ax[0].text(17.1,19,'half Kd',fontsize=8);ax[0].text(18.1,19,'policy',fontsize=8);fig.tight_layout();fig.savefig(r/'fl_intervention_recovery.png',dpi=160);plt.close(fig)
manifest=dict(git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),scope='diagnostic artifacts only; production code/config/checkpoints were not modified; no training',files={},experiments=[])
for name in ('diagnose.py','analyze.py','consolidate.py','report.md','evidence.json'):
 f=r/name;manifest['files'][name]=hashlib.sha256(f.read_bytes()).hexdigest()
for f in sorted(r.glob('*/metadata.json')):
 d=json.loads(f.read_text());manifest['experiments'].append(dict(directory=f.parent.name,has_trace=(f.parent/'trace.npz').exists(),arguments=d['arguments'],checkpoint=d['checkpoint']))
manifest['checkpoints']={}
for f in {x['checkpoint'] for x in manifest['experiments']}:
 f=Path(f);manifest['checkpoints'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
(r/'manifest.json').write_text(json.dumps(manifest,indent=2));print('saved report, recovery figure, manifest;',sum(x['has_trace'] for x in manifest['experiments']),'completed experiment runs')
