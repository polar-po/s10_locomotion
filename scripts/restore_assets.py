"""고정 commit의 S10 URDF·메시를 복원합니다. 기존 파일은 덮어쓰지 않습니다."""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from s10_locomotion.assets.paths import ASSETS_DIR, MODEL_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="다운로드 없이 원본 해시만 확인")
    parser.add_argument("--source", type=Path, help="고정 버전 deep_robotics_model checkout에서 복사")
    args = parser.parse_args()
    manifest = json.loads((ASSETS_DIR / "model_manifest.json").read_text())
    checked = 0
    for relative, expected in manifest["files"].items():
        target = MODEL_ROOT / relative
        if not target.exists():
            if args.check:
                raise FileNotFoundError(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            if args.source:
                data = (args.source / relative).read_bytes()
            else:
                url = f"https://raw.githubusercontent.com/DeepRoboticsLab/deep_robotics_model/{manifest['commit']}/{relative}"
                with urllib.request.urlopen(url, timeout=120) as response:
                    data = response.read()
            if hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"원본 해시 불일치: {relative}")
            with target.open("xb") as output:
                output.write(data)
        if hashlib.sha256(target.read_bytes()).hexdigest() != expected["sha256"]:
            raise ValueError(f"기존 모델이 원본과 다릅니다. 덮어쓰지 않습니다: {target}")
        checked += 1
    print(f"고정 모델 {checked}개 파일의 해시 확인 완료: {manifest['commit']}")


if __name__ == "__main__":
    main()
