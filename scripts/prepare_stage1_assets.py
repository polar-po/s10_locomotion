"""물리 실행 없이 1단계 v2 전용 USD를 준비합니다."""

import json

from s10_locomotion.assets.stage1_model import STAGE1_USD_PATH, prepare_stage1_model

if __name__ == "__main__":
    print(json.dumps({"usd": str(STAGE1_USD_PATH), **prepare_stage1_model()}, ensure_ascii=False, indent=2))
