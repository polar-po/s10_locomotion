"""v10 실제 생성 함수로 네 지형과 스폰 분포를 HTML에 표시합니다. 물리/학습은 실행하지 않습니다."""

import argparse
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import trimesh
from plotly.subplots import make_subplots

from isaaclab.utils import replace

from isaaclab_tasks.utils import resolve_task_config

import s10_locomotion.tasks  # noqa: F401
from s10_locomotion.tasks.locomotion.config.s10.stage1.terrains import surface_spawn_samples


def terrain_preview(cfg, row=0, span=16.0, seed=42):
    generator = cfg.scene.terrain.terrain_generator
    if cfg.stage1_revision != 10 or not 0 <= row < generator.num_rows:
        raise ValueError("v10과 유효한 지형 행을 선택하세요.")
    if span < 16 or not np.isclose(span / 8, round(span / 8)):
        raise ValueError("표시 폭은 16m 이상의 8m 배수여야 합니다.")
    rng = np.random.default_rng(seed)
    previous = np.random.get_state()
    np.random.seed(seed)
    names = tuple(generator.sub_terrains)
    figure = make_subplots(rows=2, cols=2, specs=[[{"type": "surface"}] * 2] * 2, subplot_titles=names)
    try:
        for index, name in enumerate(names):
            sub = replace(
                generator.sub_terrains[name],
                size=(span, span),
            )
            if hasattr(sub, "horizontal_scale"):
                sub.horizontal_scale = generator.horizontal_scale
                sub.vertical_scale = generator.vertical_scale
                sub.slope_threshold = generator.slope_threshold
            meshes, _ = sub.function((row + 0.5) / generator.num_rows, sub)
            mesh = trimesh.util.concatenate(meshes)
            mesh.apply_translation((-span / 2, -span / 2, 0))
            vertices = np.asarray(mesh.vertices)
            x, y = np.unique(vertices[:, 0]), np.unique(vertices[:, 1])
            height = np.zeros((len(x), len(y)))
            height[np.searchsorted(x, vertices[:, 0]), np.searchsorted(y, vertices[:, 1])] = vertices[:, 2]
            plot_row, plot_col = divmod(index, 2)
            figure.add_trace(
                go.Surface(x=x, y=y, z=height.T, colorscale="Earth", showscale=False, name=name),
                row=plot_row + 1,
                col=plot_col + 1,
            )
            samples = surface_spawn_samples(
                mesh,
                (span, span),
                generator.horizontal_scale,
                generator.spawn_half_extent,
                generator.spawn_support_extent,
            )
            chosen = samples[rng.integers(len(samples), size=250)].copy()
            chosen[:, :2] += rng.uniform(-0.5, 0.5, size=(len(chosen), 2)) * generator.horizontal_scale
            figure.add_trace(
                go.Scatter3d(
                    x=chosen[:, 0],
                    y=chosen[:, 1],
                    z=chosen[:, 2] + 0.02,
                    mode="markers",
                    marker={"size": 2, "color": "red"},
                    name="uniform XY / support upper bound",
                    showlegend=index == 0,
                ),
                row=plot_row + 1,
                col=plot_col + 1,
            )
    finally:
        np.random.set_state(previous)
    figure.update_scenes(aspectmode="data", xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]")
    figure.update_layout(
        title=f"S10 v10 · terrain row {row} · central {span:g}m of 64m region · red: spawn support height",
        height=950,
    )
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Research-S10-Stage1V10-Drive-Teacher")
    parser.add_argument("--row", type=int, default=0)
    parser.add_argument("--span", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    cfg, _ = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", overrides=())
    try:
        figure = terrain_preview(cfg, args.row, args.span, args.seed)
    except ValueError as error:
        parser.error(str(error))
    output = args.output or Path("results") / f"terrain_v10_{datetime.now():%Y%m%d_%H%M%S_%f}.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        stream.write(figure.to_html(include_plotlyjs=True, full_html=True))
    print(f"지형 미리보기: {output.resolve()}")
    if not args.no_open:
        webbrowser.open(output.resolve().as_uri())


if __name__ == "__main__":
    main()
