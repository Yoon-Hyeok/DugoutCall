"""
구장 효과 — 실제 wOBA − xwOBA 의 구장별 평균
------------------------------------------------------------
왜: 기존 구장 계수(05번 park_factors.csv)는 xwOBA 로 만들었는데, xwOBA 는 타구속도·발사각으로 예측한 값이라 구장 효과
    (담장 거리, 고도, 외야 크기 등)를 담지 못하고 홈 팀 전력만 섞입니다. 백테스트(28·31번)에서도 현재 구장 보정은 '보정 없음'보다 나빴습니다.
    반면 '실제 wOBA − xwOBA' 의 구장별 평균(홈 팀 타석 기준)을 표본 수축(n/(n+K), K=3,000)해 더하는 방식은 가장 낮은 오차였습니다(31번).

방법: 홈 팀 타석(bat_home==1)에서 (실제 woba_value − estimated_woba_using_speedangle)를 구장(home_team)별로 평균 → delta = (평균 − 리그 평균) × n/(n+K)
      (리그 평균을 빼는 이유: 실제 wOBA 와 xwOBA 는 척도가 달라 전체가 한쪽으로 쏠려 있어, 모든 구장에 같은 값을 더하면 '구장 효과'가 아니라 평행 이동이 되기 때문)
      앱은 그 구장에서의 예상 xwOBA 에 delta 를 그대로 더합니다.

    python 22_park_effect.py
입력: statcast_raw_*.parquet     산출물: park_delta.csv (team, delta, gap, n)   → data/ 로 복사한 뒤 24_build_app_data.py --write
"""
from backtest_common import load_pa, TARGET

K = 3000

pitch, pa = load_pa()
hm = pa[pa["bat_home"] == 1].copy()
hm["gap"] = hm["woba"] - hm[TARGET]
g = hm.groupby("home_team").agg(gap=("gap", "mean"), n=("gap", "size")).reset_index().rename(columns={"home_team": "team"})
mean_gap = float((g["gap"] * g["n"]).sum() / g["n"].sum())   # 리그 전체 평균 차이(xwOBA 와 wOBA 의 척도 차이 포함)는 빼서 구장 간 상대 차이만 남김
g["delta"] = (g["gap"] - mean_gap) * g["n"] / (g["n"] + K)
g = g.sort_values("delta", ascending=False)
g[["team", "delta", "gap", "n"]].round(5).to_csv("park_delta.csv", index=False)
print(g.round(4).to_string(index=False))
print("\n저장됨: park_delta.csv  (양수 = 실제 결과가 타구 질 예측보다 좋게 나오는 타자 친화 구장)")
try:
    import shutil, os
    if os.path.isdir("../data"):
        shutil.copy("park_delta.csv", "../data/park_delta.csv"); print("  -> data/park_delta.csv 에도 저장")
except Exception:
    pass
