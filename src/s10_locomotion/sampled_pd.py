"""Evaluation-only sampled PD with a zero-order hold and full-joint traces."""

import json
import math

import numpy as np


JOINT_FIELDS = (
    "position_raw_rad", "velocity_raw_radps",
    "position_delayed_rad", "velocity_delayed_radps",
    "position_before_rad", "velocity_before_radps",
    "requested_Nm", "held_applied_Nm",
    "random_stiffness", "random_damping",
)


class SampledPD:
    """Run the unchanged explicit motor law once per controller tick.

    Hold the final torque (including saturation and strength) between ticks.
    Delay buffers advance only on controller ticks. The Python schedule is
    opt-in for evaluation; it is not a training/CUDA-graph implementation.
    """

    def __init__(self, hold_steps, record=None):
        if not isinstance(hold_steps, int) or hold_steps < 1:
            raise ValueError("hold_steps must be a positive integer")
        self.hold_steps = hold_steps
        self.record = record
        self.calls = 0
        self.updates = 0
        self.delayed = None

    def check_reset_boundary(self):
        if self.calls % self.hold_steps:
            raise RuntimeError("actuator reset during a held PD interval")

    def capture_delayed(self, action):
        self.delayed = (action.joint_positions.clone(), action.joint_velocities.clone())

    def compute(self, actuator, action, joint_pos, joint_vel):
        update = self.calls % self.hold_steps == 0
        raw = None
        if self.record is not None:
            raw = (action.joint_positions.clone(), action.joint_velocities.clone())
        if update:
            result = actuator._compute_pd(action, joint_pos, joint_vel)
            self.updates += 1
        else:
            # No new delayed command, torque calculation, or speed clipping.
            action.joint_efforts = actuator.applied_effort
            action.joint_positions = None
            action.joint_velocities = None
            result = action
        if self.record is not None:
            import torch

            values = (*raw, *self.delayed, joint_pos, joint_vel, actuator.computed_effort,
                      actuator.applied_effort, actuator.random_stiffness, actuator.random_damping)
            self.record(torch.stack(values, dim=-1), update)
        self.calls += 1
        return result


def band_rms(velocity, dt, low=80.0, high=100.0):
    """RMS of the common absolute-frequency band, including Nyquist once."""
    x = np.asarray(velocity, dtype=np.float64)
    x = x - x.mean(axis=0)
    n = len(x)
    freq = np.fft.rfftfreq(n, dt)
    power = np.abs(np.fft.rfft(x, axis=0)) ** 2
    power[1:-1 if n % 2 == 0 else None] *= 2
    selected = (freq >= low - 1e-8) & (freq <= high + 1e-8)
    return np.sqrt(power[selected].sum(axis=0)) / n


class SampledPDEvaluation:
    """Attach only to this evaluator's robot; assert actual cadence every step."""

    def __init__(self, env, cases, output, physics_dt, hold_steps, duration, trace):
        from s10_locomotion.actuator.PDActuator import RandomPDActuator

        self.dt = float(physics_dt)
        self.hold_steps = hold_steps
        self.decimation = round(env.step_dt / self.dt)
        self.policy_steps = round(duration / env.step_dt)
        self.total = self.policy_steps * self.decimation
        self.cases, self.output, self.trace = cases, output, trace
        self.actuators = dict(env.scene["robot"].actuators.items())
        if sum(act.num_joints for act in self.actuators.values()) != 16:
            raise RuntimeError("expected exactly 16 S10 actuator joints")
        if self.decimation % hold_steps:
            raise ValueError("nonintegral controller ticks per policy step")
        self.models, self.arrays = {}, {}
        self.resets = []
        self.step = None
        for name, act in self.actuators.items():
            if not isinstance(act, RandomPDActuator):
                raise TypeError(f"{name} is not the S10 explicit RandomPDActuator")
            if getattr(act, "sampled_pd_experiment", None) is not None:
                raise RuntimeError("sampled PD already attached")
            if trace:
                self.arrays[name] = np.lib.format.open_memmap(
                    output / f"joint_physics_{name}.npy", mode="w+", dtype=np.float32,
                    shape=(self.total, len(cases), act.num_joints, len(JOINT_FIELDS)))
                def record(values, update, group=name):
                    self._record(group, values, update)
            else:
                record = None
            model = SampledPD(hold_steps, record)
            self.models[name] = model
            act.sampled_pd_experiment = model

    def _record(self, group, values, update):
        model = self.models[group]
        if self.step is None or not self.step * self.decimation <= model.calls < (self.step + 1) * self.decimation:
            raise RuntimeError("unexpected actuator compute outside policy interval")
        if update != (model.calls % self.hold_steps == 0):
            raise RuntimeError("PD tick alignment mismatch")
        self.arrays[group][model.calls] = values.detach().cpu().numpy()

    def begin_policy_step(self, step):
        if self.step is not None or any(m.calls != step * self.decimation for m in self.models.values()):
            raise RuntimeError("unexpected physics cadence before policy step")
        self.step = step

    def end_policy_step(self, dones):
        calls = (self.step + 1) * self.decimation
        if any(m.calls != calls or m.updates != calls // self.hold_steps for m in self.models.values()):
            raise RuntimeError("physics/PD compute cadence mismatch")
        self.resets.append(dones.detach().cpu().numpy().reshape(-1).astype(bool))
        self.step = None

    def close(self):
        for act in self.actuators.values():
            if getattr(act, "sampled_pd_experiment", None) is not None:
                del act.sampled_pd_experiment
        for arr in self.arrays.values():
            arr.flush()

    def save(self):
        from s10_locomotion.physics_diagnostics import spectrum_metrics

        if any(m.calls != self.total for m in self.models.values()):
            raise RuntimeError("incomplete sampled PD run")
        reset = np.stack(self.resets)
        info = dict(physics_dt=self.dt, pd_dt=self.dt * self.hold_steps,
                    policy_dt=self.dt * self.decimation, hold_steps=self.hold_steps,
                    fields=JOINT_FIELDS, cases=self.cases,
                    groups={name: dict(joints=list(act.joint_names), physics_calls=self.models[name].calls,
                                       pd_updates=self.models[name].updates)
                            for name, act in self.actuators.items()})
        (self.output / "pd_cadence.json").write_text(json.dumps(info, indent=2))
        if not self.trace:
            return
        np.savez_compressed(self.output / "joint_physics_index.npz", reset=reset,
                            time_s=np.arange(self.total) * self.dt,
                            policy_step=np.arange(self.total) // self.decimation,
                            pd_update=np.arange(self.total) % self.hold_steps == 0)
        # Full trajectory is on disk. Compare absolute frequency bands in equal
        # 0.5-second windows, not step-to-step differences at unequal sample rates.
        width = round(0.5 / self.dt)
        windows = [(i, i + width) for i in range(0, self.total - width + 1, width)]
        rows = []
        for i, case in enumerate(self.cases):
            groups = {}
            for name, arr in self.arrays.items():
                names = list(self.actuators[name].joint_names)
                velocity = np.asarray(arr[:, i, :, JOINT_FIELDS.index("velocity_before_radps")])
                if not np.isfinite(arr[:, i]).all():
                    raise RuntimeError("non-finite joint physics trace")
                if self.hold_steps > 1:
                    torque = arr[:, i, :, JOINT_FIELDS.index("held_applied_Nm")]
                    blocks = torque.reshape(-1, self.hold_steps, len(names))
                    if not np.array_equal(blocks, np.broadcast_to(blocks[:, :1], blocks.shape)):
                        raise RuntimeError("applied torque was not held between PD ticks")
                valid = [(a, b) for a, b in windows
                         if not reset[a // self.decimation:(b - 1) // self.decimation + 1, i].any()]
                data = {}
                if valid:
                    rms = np.stack([band_rms(velocity[a:b], self.dt) for a, b in valid])
                    ac = np.stack([spectrum_metrics(velocity[a:b], self.dt)["ac_rms_radps"] for a,b in valid])
                    peak = rms.argmax(axis=0)
                    for j, joint in enumerate(names):
                        a, end = valid[int(peak[j])]
                        data[joint] = dict(max_band_80_100_rms_radps=float(rms[peak[j], j]),
                                           max_ac_rms_radps=float(ac[:, j].max()),
                                           peak_band_window_start_s=a * self.dt,
                                           peak_band_window_end_s=end * self.dt,
                                           valid_windows=len(valid))
                    final = round(3 / self.dt)
                    if not reset[(self.total - final) // self.decimation:, i].any():
                        metrics = spectrum_metrics(velocity[-final:], self.dt)
                        for j, joint in enumerate(names):
                            data[joint]["final_stop"] = {k: float(v[j]) for k,v in metrics.items()}
                groups[name] = data
            rows.append(dict(case=case, groups=groups))
        info["case_metrics"] = rows
        (self.output / "joint_physics_summary.json").write_text(json.dumps(info, indent=2, allow_nan=False))
        for arr in self.arrays.values():
            arr.flush()
