"""프로젝트 내부 모델 경로. import 시 다운로드·변환하지 않습니다."""

from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent
MODEL_ROOT = ASSETS_DIR / "data" / "s10"
URDF_PATH = MODEL_ROOT / "S10" / "urdf" / "S10.urdf"
CONVERTED_DIR = MODEL_ROOT / "converted"
USD_PATH = CONVERTED_DIR / "s10.usd"


def get_s10_usd_path() -> str:
    """모델 생성은 scripts/prepare_assets.py로 명시적으로 수행합니다."""
    return str(USD_PATH)
