"""현재 프로젝트의 학습 실행과 GPU 점검이 겹치지 않도록 하는 보조 검사입니다."""

from __future__ import annotations

import os
from pathlib import Path


def active_training(proc_root=Path("/proc")):
    """명령 인자를 개별 토큰으로 확인합니다. 소스 문자열에 든 train.py는 매칭하지 않습니다."""
    found = []
    for entry in Path(proc_root).iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            argv = [part.decode(errors="replace") for part in (entry / "cmdline").read_bytes().split(b"\0") if part]
        except (OSError, PermissionError):
            continue
        # python -c의 소스, bash -c의 셸 문자열을 실행 파일 인자로 오인하지 않습니다.
        if "-c" in argv[:3]:
            continue
        script = next(
            (
                arg
                for arg in argv
                if Path(arg).name
                in {
                    "train.py",
                    "train_stage1.sh",
                    "train_flat_batch.py",
                }
            ),
            None,
        )
        if script is None:
            script = next(
                (
                    argv[index]
                    for index in range(len(argv) - 1)
                    if Path(argv[index]).name in {"isaaclab", "isaaclab.cli"} and argv[index + 1] == "train"
                ),
                None,
            )
        if script:
            found.append({"pid": int(entry.name), "entrypoint": script})
    return sorted(found, key=lambda item: item["pid"])
