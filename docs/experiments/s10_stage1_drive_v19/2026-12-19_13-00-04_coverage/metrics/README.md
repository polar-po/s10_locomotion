# 센서 이력 정책 진단 지표

overview.csv부터 확인하고 tracking/stop/posture/actuation/contact/terrain을 구분해서 봅니다.

각 iteration 값은 그 iteration에 수집된 종료 에피소드들의 조건별 표본·사건을 합쳐 계산합니다. tail_mean은 iteration scalar의 산술평균입니다. 최고값 지표의 tail_mean은 구간 최고값이 아닙니다.

last_sample_count는 sample_count_iteration의 조건별 표본/사건 수입니다. 지표가 마지막으로 기록된 시점과 표본 수 시점이 다르면 현재 값으로 해석하지 않습니다. 표본 0은 해당 없음이며 0초·0오차로 대체하지 않습니다.

주기 지표는 정책 주기로 계측하며 종료 직전 리셋 구간을 제외합니다. 접촉점 속도·지면 평면 관련 approx 지표는 근사값입니다. 자세한 정의: docs/sensor_metrics.md
