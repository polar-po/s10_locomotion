"""원본 URDF의 FK/Jacobian을 읽는 정적 분석 도구. 정책 행동에는 연결하지 않습니다."""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from s10_locomotion.assets.paths import URDF_PATH


class LegKinematics:
    def __init__(self, leg, path=URDF_PATH):
        joints = {j.get("name"): j for j in ET.parse(path).getroot().findall("joint")}
        self.chain = [joints[f"{leg}_{name}_joint"] for name in ("hipx", "hipy", "knee", "wheel")]
        self.nominal = np.array([0, -0.5 if leg.startswith("f") else 0.5, 1 if leg.startswith("f") else -1])
        self.bounds = np.array(
            [[float(j.find("limit").get(key)) for j in self.chain[:3]] for key in ("lower", "upper")]
        )
        self.origins, self.axes = [], []
        for joint in self.chain:
            origin = joint.find("origin")
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
                transform[:3, :3] = Rotation.from_euler(
                    "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
                ).as_matrix()
            self.origins.append(transform)
            self.axes.append(np.fromstring(joint.find("axis").get("xyz"), sep=" "))

    def forward(self, q, jacobian=False):
        transform = np.eye(4)
        origins, axes = [], []
        for i, (origin, axis) in enumerate(zip(self.origins, self.axes, strict=True)):
            transform = transform @ origin
            if i < 3:
                origins.append(transform[:3, 3].copy())
                axes.append(transform[:3, :3] @ axis)
                motion = np.eye(4)
                motion[:3, :3] = Rotation.from_rotvec(axis * q[i]).as_matrix()
                transform = transform @ motion
        position = transform[:3, 3]
        if jacobian:
            return np.stack([np.cross(axis, position - origin) for axis, origin in zip(axes, origins, strict=True)], 1)
        return position

    def inverse(self, position, initial=None, margin=0.02):
        initial = self.nominal if initial is None else initial
        lower, upper = self.bounds[0] + margin, self.bounds[1] - margin
        result = least_squares(
            lambda q: self.forward(q) - position,
            initial,
            jac=lambda q: self.forward(q, True),
            bounds=(lower, upper),
            xtol=1e-10,
            ftol=1e-10,
            gtol=1e-10,
        )
        return result.x, float(np.linalg.norm(result.fun))


def analyze_gait_workspace(half_travel=(0.12, 0.05), clearance=0.05, minimum_swing_s=0.14, directions=16, samples=31):
    """기본 높이에서 수평 타원 경계의 가상 swing 복귀 경로를 정적으로 표본 검사합니다.

    충돌·접촉·토크·실제 보행의 검증이 아닙니다. min swing time은 경로별 관절 속도와
    함께 확인할 실험 후보이며, 로봇의 최적 주기를 도출하는 물리 법칙이 아닙니다.
    """
    results = []
    phase = np.linspace(0, 1, samples)
    for leg in ("fl", "fr", "hl", "hr"):
        model = LegKinematics(leg)
        nominal = model.forward(model.nominal)
        maximum_error, maximum_speed, minimum_margin = 0.0, 0.0, float("inf")
        for angle in np.linspace(0, 2 * np.pi, directions, endpoint=False):
            endpoint = np.asarray(half_travel) * [np.cos(angle), np.sin(angle)]
            q, poses = model.nominal.copy(), []
            for s in phase:
                target = nominal + [
                    endpoint[0] * (1 - 2 * s),
                    endpoint[1] * (1 - 2 * s),
                    clearance * np.sin(np.pi * s) ** 2,
                ]
                q, error = model.inverse(target, q)
                maximum_error = max(maximum_error, error)
                minimum_margin = min(minimum_margin, float(np.minimum(q - model.bounds[0], model.bounds[1] - q).min()))
                poses.append(q.copy())
            speeds = np.diff(poses, axis=0) / (minimum_swing_s / (samples - 1))
            maximum_speed = max(maximum_speed, float(np.abs(speeds).max()))
        results.append(
            dict(
                leg=leg,
                maximum_position_error_m=maximum_error,
                maximum_joint_speed_radps=maximum_speed,
                minimum_joint_margin_rad=minimum_margin,
            )
        )
    return results
