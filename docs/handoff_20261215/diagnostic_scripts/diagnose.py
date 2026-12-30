"""Read-only production diagnosis: isolated environment overrides, no training or source patch."""
import argparse, csv, json, math, time, types
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config
from s10_locomotion.evaluation import configure_evaluation, InclineCfg, KinematicEvaluationCommand, EvaluationVelocityCommand
from s10_locomotion.training import create_playback_runner
from s10_locomotion.tasks.locomotion.config.s10.stage1.signals import planar_velocity, roll_pitch, yaw_velocity
from isaaclab.utils.math import quat_apply_inverse

p=argparse.ArgumentParser()
p.add_argument('--mode',choices=['slope','motion','speed','walkshape','gain','plant','batchfault'],required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--walking',action='store_true')
p.add_argument('--revision',type=int,default=15)
p.add_argument('--play-profile',action='store_true')
p.add_argument('--compact',action='store_true')
p.add_argument('--settle-pd',action='store_true')
p.add_argument('--physics-dt',type=float)
p.add_argument('--capture-substeps',action='store_true')
p.add_argument('--capture-after',type=float,default=0.)
p.add_argument('--truth-input',action='store_true')
p.add_argument('--halve-kd-at',type=float)
p.add_argument('--halve-on-fault',action='store_true')
p.add_argument('--release-after-half',action='store_true')
p.add_argument('--replay',type=Path)
p.add_argument('--no-graph',action='store_true')
p.add_argument('--duration',type=float,default=45.)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--randomized',action='store_true')
add_launcher_args(p)
a=p.parse_args()
a.visualizer,a.video,a.video_length,a.real_time=['none'],False,None,False
walking=a.walking
if a.mode=='batchfault':
    cases=[dict(angle=0,command=(.5,0.,0.),arm='policy',repeat=r) for r in range(32)]
elif a.mode=='plant':
    cases=[dict(angle=0,command=(0.,0.,0.),arm='plant',repeat=0,start_wheel_qd=qd,kd=kd) for qd in (-9.,13.5,0.) for kd in (.8196168,.4098084)]
elif a.mode=='slope':
    cases=[dict(angle=angle,command=(0.,0.,0.),arm=arm,repeat=r) for angle in (0,-5,5,-10,10,-15,15) for r in range(2) for arm in ('policy','pd')]
elif a.mode=='motion':
    cases=[dict(angle=0,command=(.5,0.,0.),arm=arm,repeat=r) for r in range(3) for arm in ('policy','truth','pd')]
elif a.mode=='gain':
    cases=[dict(angle=0,command=(.5,0.,0.),arm=arm,repeat=r) for r in range(2) for arm in ('policy','gain1.1','gain1.25','gain1.5')]
elif a.mode=='speed':
    speeds=(.3,.5,.75,1.,1.5) if not walking else (.15,.3,.5,.75,1.)
    cmds=[(s,0.,0.) for s in speeds]+[(0.,0.,s) for s in (.25,.5,.75,1.)]
    cases=[dict(angle=0,command=c,arm=arm,repeat=0) for c in cmds for arm in (('policy','truth') if a.revision==15 else ('policy',))]
else:
    cases=[dict(angle=0,command=(.3,0.,0.),arm=arm,repeat=r) for r in range(3) for arm in ('policy','hipzero','pd')]
if a.compact:cases=[dict(angle=0,command=(.5,0.,0.),arm='policy',repeat=0)]
replay=None
if a.replay:
    with a.replay.open() as f:replay=np.array([[float(r['command_'+k]) for k in ('vx','vy','yaw')] for r in csv.DictReader(f)])
class Command(KinematicEvaluationCommand if a.revision==15 else EvaluationVelocityCommand):
    def _update_command(self):
        if not hasattr(self,'diagnostic_targets'):
            self.diagnostic_targets=torch.tensor(self.cfg.evaluation_targets,device=self.device)
        t=self._env.common_step_counter*self._env.step_dt
        moving=(t>=2) and (a.mode in ('speed','gain') or t<8)
        factor=min((t-2)/.3,1.) if moving else (max(1-(t-8)/.3,0.) if t>=8 and a.mode not in ('speed','gain') else 0.)
        if replay is not None:
            index=min(round(t/self._env.step_dt),len(replay)-1)
            self.vel_command_b[:]=torch.as_tensor(replay[index],device=self.device)
        else:self.vel_command_b[:]=self.diagnostic_targets*factor
        self.target[:]=self.vel_command_b
        self.segment_age.fill_(t if t<2 else (t-2 if moving else t-8))
        self._advance_gait()

task=('Research-S10-Stage1V15-' if a.revision==15 else 'Research-S10-Stage1-')+('Walk' if walking else 'Drive')
cfg,agent=resolve_task_config(task,'rsl_rl_cfg_entry_point',play_mode=True,overrides=())
original_gains=dict(cfg.events.randomize_actuator_gains.params)
configure_evaluation(cfg,cases,a.randomized,a.seed)
if a.play_profile:
    cfg.events.randomize_actuator_gains.params=original_gains
g=cfg.scene.terrain.terrain_generator
g.size=(96. if a.mode in ('speed','gain') else 48.,8.)
g.sub_terrains={('flat' if i==0 else f'case_{i}'):InclineCfg(proportion=1/len(cases),angle_degrees=c['angle']) for i,c in enumerate(cases)}
if a.compact:
    from s10_locomotion.playback import prepare_configs
    args=argparse.Namespace(task=task,train_env_cfg=False,checkpoint=checkpoint if 'checkpoint' in globals() else Path('logs/rsl_rl/s10_stage1_drive_v15/2026-12-14_23-17-34/model_4999.pt'),num_envs=1,seed=a.seed,training_disturbances=False,raw_commands=False,untrained_limits=False,training_map=False)
    cfg,agent=prepare_configs(args)
    cfg.commands.base_velocity.evaluation_targets=tuple(tuple(c['command']) for c in cases)
if a.mode=='batchfault':
    cfg.events.randomize_reset_base.params['pose_range']={axis:((-.05235987756,.05235987756) if axis in ('roll','pitch') else (-math.pi,math.pi) if axis=='yaw' else (0.,0.)) for axis in ('x','y','z','roll','pitch','yaw')}
cfg.commands.base_velocity.class_type=Command
cfg.episode_length_s=1000
cfg.terminations.time_out=None
cfg.terminations.terrain_out_of_bounds=None
if not a.compact:cfg.events.randomize_reset_base.params['velocity_range']={axis:(0.,0.) for axis in ('x','y','z','roll','pitch','yaw')}
if a.physics_dt:
    cfg.sim.dt=a.physics_dt
    cfg.decimation=round(.02/a.physics_dt)
if a.no_graph:
    cfg.sim.physics.use_cuda_graph=False
if not a.compact:agent=handle_deprecated_rsl_rl_cfg(agent,check_rsl_rl_version())
agent.algorithm.symmetry_cfg=None
checkpoint=Path('logs/rsl_rl/s10_stage1_walk_v15/2026-12-15_03-12-59/model_4999.pt' if walking else 'logs/rsl_rl/s10_stage1_drive_v15/2026-12-14_23-17-34/model_4999.pt').resolve()
if a.revision==5:
    run=Path('logs/rsl_rl/s10_stage1_walk_v5/2026-12-07_06-29-52' if walking else 'logs/rsl_rl/s10_stage1_drive_v5/2026-12-07_00-48-54')
    checkpoint=max(run.glob('model_*.pt'),key=lambda p:int(p.stem.split('_')[-1])).resolve()
a.output.mkdir(parents=True,exist_ok=False)
(a.output/'metadata.json').write_text(json.dumps(dict(arguments={k:str(v) for k,v in vars(a).items()},cases=cases,checkpoint=str(checkpoint)),indent=2))
rows={}
def rec(k,v): rows.setdefault(k,[]).append(v.detach().cpu().numpy().copy())
with launch_simulation(cfg,a):
    env=gym.make(task,cfg=cfg)
    try:
        w=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions); b=env.unwrapped
        runner=create_playback_runner(w,agent);runner.load(str(checkpoint),map_location=w.device)
        policy=runner.get_inference_policy(device=w.device)
        term=b.command_manager.get_term('base_velocity');robot=b.scene['robot']; d=robot.data
        if hasattr(term,'episode_duration'):term.episode_duration.fill_(1000)
        wheel=robot.actuators['wheel']; names=list(wheel.joint_names)
        frozen_action=None
        if a.mode=='plant':
            from isaaclab.utils.math import quat_from_euler_xyz,quat_apply
            snap=np.load('results/investigation_20261215/compact_capturelate/trace.npz');ix=1500
            q=d.default_joint_pos.torch.clone();qd=torch.zeros_like(q)
            q[:,term.leg_ids]=torch.as_tensor(snap['q'][ix,0],device=b.device)
            qd[:,term.leg_ids]=torch.as_tensor(snap['qd'][ix,0],device=b.device)
            qd[:,term.wheel_joint_ids]=torch.as_tensor(snap['wheel_qd'][ix,0],device=b.device)
            qd[:,term.wheel_joint_ids[0]]=torch.tensor([c['start_wheel_qd'] for c in cases],device=b.device)
            pose=d.default_root_pose.torch.clone();pose[:,:3]=b.scene.env_origins;pose[:,2]+=float(snap['position'][ix,0,2])
            roll=torch.full((len(cases),),float(snap['tilt'][ix,0,0]),device=b.device);pitch=torch.full_like(roll,float(snap['tilt'][ix,0,1]));pose[:,3:]=quat_from_euler_xyz(roll,pitch,torch.zeros_like(roll))
            vel=torch.zeros((len(cases),6),device=b.device);vel[:,:3]=quat_apply(pose[:,3:],torch.as_tensor(snap['truth'][ix,0],device=b.device).expand(len(cases),-1));vel[:,5]=float(snap['yaw'][ix,0])
            robot.write_root_pose_to_sim_index(root_pose=pose);robot.write_root_velocity_to_sim_index(root_velocity=vel)
            robot.write_joint_state_to_sim_index(position=q,velocity=qd)
            wheel.random_damping[:]=torch.tensor([c['kd'] for c in cases],device=b.device)[:,None]
            frozen_action=torch.zeros((len(cases),16),device=b.device)
            scales=torch.tensor([.125,.25,.25]*4,device=b.device);frozen_action[:,:12]=(torch.as_tensor(snap['qtarget'][ix,0],device=b.device)-d.default_joint_pos.torch[:,term.leg_ids])/scales
            frozen_action[:,-4:]=torch.as_tensor(snap['wtarget'][ix,0],device=b.device)/5
            try:
                H=d.mass_matrix.torch;np.savez_compressed(a.output/'mass_matrix.npz',matrix=H.cpu().numpy(),armature=d.joint_armature.torch.cpu().numpy())
            except Exception as error:print('MASS_PROBE',repr(error),flush=True)
        diag={k:torch.zeros_like(wheel.computed_effort) for k in ('q','qd','targetq','targetqd','delayedqd','torque','kp','kd')}
        substeps=torch.zeros((round(a.duration/cfg.sim.dt)*2+1024,len(cases),4,4),device=b.device) if a.capture_substeps else None
        subindex=torch.zeros(1,dtype=torch.long,device=b.device)
        original=wheel.compute
        def compute(self,control_action,joint_pos,joint_vel):
            diag['q'].copy_(joint_pos);diag['qd'].copy_(joint_vel)
            diag['targetq'].copy_(control_action.joint_positions);diag['targetqd'].copy_(control_action.joint_velocities)
            result=original(control_action,joint_pos,joint_vel)
            diag['torque'].copy_(self.computed_effort);diag['kp'].copy_(self.random_stiffness);diag['kd'].copy_(self.random_damping)
            diag['delayedqd'].copy_(self.velocities_delay_buffer.compute.__self__._circular_buffer.buffer[-1] if False else self.computed_effort/self.random_damping+joint_vel)
            if substeps is not None and b.common_step_counter*b.step_dt>=a.capture_after:
                substeps.index_copy_(0,subindex,torch.stack((joint_vel,diag['targetqd'],self.computed_effort,self.applied_effort),-1).unsqueeze(0))
                subindex.add_(1)
            return result
        wheel.compute=types.MethodType(compute,wheel)
        (a.output/'mapping.json').write_text(json.dumps(dict(wheel_names=names,wheel_joint_ids=str(wheel.joint_indices),term_ids=str(term.wheel_joint_ids),robot_names=robot.joint_names,physics=str(cfg.sim.physics),origins=b.scene.env_origins.cpu().tolist()),indent=2))
        pdmask=torch.tensor([c['arm']=='pd' for c in cases],device=b.device)
        truthmask=torch.tensor([c['arm']=='truth' or a.truth_input for c in cases],device=b.device)
        hipmask=torch.tensor([c['arm']=='hipzero' for c in cases],device=b.device)
        b.obs_buf=b.observation_manager.compute();obs=w.get_observations()
        start=time.monotonic(); interventions=[]
        fault_time=torch.full((len(cases),),-1.,device=b.device);frozen_batch=torch.zeros((len(cases),16),device=b.device);lowered=torch.zeros(len(cases),dtype=torch.bool,device=b.device)
        with torch.inference_mode():
            for i in range(round(a.duration/b.step_dt)):
                rec('t',torch.full((len(cases),),i*b.step_dt,device=b.device))
                rec('command',term.command);rec('truth',obs['velocity_target'] if 'velocity_target' in obs else d.root_lin_vel_b.torch);rec('estimate',policy.estimate_velocity(obs) if hasattr(policy,'estimate_velocity') else d.root_lin_vel_b.torch)
                rec('position',d.root_link_pos_w.torch);rec('q',d.joint_pos.torch[:,term.leg_ids]);rec('qd',d.joint_vel.torch[:,term.leg_ids])
                rec('wheel_qd',d.joint_vel.torch[:,term.wheel_joint_ids]);rec('tilt',roll_pitch(d));rec('yaw',yaw_velocity(d));rec('heading_vel',planar_velocity(d))
                local=quat_apply_inverse(d.root_quat_w.torch[:,None,:].expand(-1,4,-1).reshape(-1,4),(d.body_pos_w.torch[:,term.wheel_ids]-d.root_pos_w.torch[:,None,:]).reshape(-1,3)).reshape(-1,4,3)
                rec('track_width',torch.stack((local[:,0,1]-local[:,1,1],local[:,2,1]-local[:,3,1]),1))
                if a.halve_kd_at is not None and i==round(a.halve_kd_at/b.step_dt):wheel.random_damping.mul_(.5)
                if a.halve_on_fault and not interventions and i*b.step_dt>=15 and abs(float(diag['qd'][0,0]))>5 and float(term.command.norm())<.001:
                    interventions.append(dict(time=i*b.step_dt,qd=float(diag['qd'][0,0]),target=float(diag['targetqd'][0,0]),kd=wheel.random_damping[0].cpu().tolist()))
                    wheel.random_damping.mul_(.5)
                    print('INTERVENTION',interventions[-1],flush=True)
                action=policy(obs)
                if truthmask.any():
                    current=obs['policy'].reshape(-1,10,policy.frame_dim)[:,-1]
                    out=policy.mlp(torch.cat((current,obs['velocity_target']),-1));out=policy.distribution.deterministic_output(out)
                    action[truthmask]=out[truthmask]
                for j,c in enumerate(cases):
                    if c['arm'].startswith('gain'):action[j,-4:]*=float(c['arm'][4:])
                action[pdmask]=0
                if a.settle_pd and i*b.step_dt<2:action[:]=0
                if hipmask.any(): action[hipmask,0:12:3]=0
                if a.mode=='batchfault':
                    t=i*b.step_dt
                    new=(fault_time<0)&(diag['qd'][:,0].abs()>5)&(term.command.norm(dim=1)<.001)&(t>=14)
                    if new.any():
                        for j in new.nonzero().flatten().cpu().tolist():interventions.append(dict(event='freeze_action',env=j,time=t,qd=float(diag['qd'][j,0]),target=float(diag['targetqd'][j,0])))
                        frozen_batch[new]=action[new];fault_time[new]=t;print('BATCH_FAULT',interventions[-1],flush=True)
                    active=fault_time>=0
                    hold=active&((t<fault_time+4) if a.release_after_half else torch.ones_like(active))
                    action[hold]=frozen_batch[hold]
                    reduce=active&(~lowered)&(t>=fault_time+3)
                    if reduce.any():
                        for j in reduce.nonzero().flatten().cpu().tolist():interventions.append(dict(event='halve_kd',env=j,time=t,qd=float(diag['qd'][j,0]),target=float(diag['targetqd'][j,0])))
                        wheel.random_damping[reduce]*=.5;lowered[reduce]=True
                if frozen_action is not None:action=frozen_action.clone()
                rec('action',action)
                obs,reward,done,info=w.step(action);policy.reset(done)
                rec('done',done);rec('reward',reward)
                rec('computed',robot.actuators.computed_effort.torch[:,term.wheel_joint_ids]);rec('applied',robot.actuators.applied_effort.torch[:,term.wheel_joint_ids])
                rec('qtarget',b.action_manager.get_term('joint_pos').processed_actions)
                rec('wtarget',b.action_manager.get_term('joint_vel').processed_actions)
                rec('reward_terms',b.reward_manager._step_reward)
                for k,v in diag.items():rec('input_'+k,v)
                if i%250==0:print('PROGRESS',i,'/',round(a.duration/b.step_dt),'elapsed',round(time.monotonic()-start,1),flush=True)
        (a.output/'interventions.json').write_text(json.dumps(interventions,indent=2))
        arrays={k:np.stack(v) for k,v in rows.items()};np.savez_compressed(a.output/'trace.npz',**arrays)
        if substeps is not None:np.savez_compressed(a.output/'substeps.npz',trace=substeps[:int(subindex.item())].cpu().numpy())
        (a.output/'reward_names.json').write_text(json.dumps(b.reward_manager.active_terms))
        print('COMPLETE',a.output,flush=True)
    finally:env.close()
