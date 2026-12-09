"""
불펜 투구수 '많음' 기준(마무리 17구 / 중간계투 20구) 검증
------------------------------------------------------------
배경: 앱의 PITCH_LEVEL_THRESHOLDS 중 선발 90구는 30·33번으로 검증했지만 마무리 17구, 중간계투 20구는 검증 기록이 없다(METHODOLOGY '한계').
      '많음'이면 교체 검토를 여는 신호가 되므로, 보직별로 기준 구수를 바꿔 가며 '그 구수 이상일 때 실제로 투수가 내려가는가'를 본다.

방법 (30번과 같은 판단 시점: 타석 k(k≥2) 직전, 내려갈 투수 = 직전 타석 투수, 정답 = 이번 타석에 다른 투수가 던지는가)
  · 대상: 그 경기 선발이 아닌 투수. 보직은 pitcher_roles.csv 의 마무리 / 중간계투 (보직이 없는 투수는 제외). 보직은 데이터 전체 기간으로 정해져 있어 약간 낙관적일 수 있다.
  · 기준 T = 9~30구. 지표: 검토비율(판단 시점 중 구수 ≥ T), 정밀도(그 중 실제로 내려간 비율), 리프트(정밀도 ÷ 기준 교체율), 재현율(실제 교체 중 구수 ≥ T 인 비율).
  · [1] 구수 구간별 교체율  [2] 기준별 지표  [3] 시즌별 리프트(안정성)  [4] 새 이닝 시작 / 이닝 도중 나눈 지표
  ※ 이 백테스트는 '감독이 교체한 순간을 맞히는가'이지 '교체가 옳은가'가 아니다.

    python 47_validate_reliever_pitchcount.py     (statcast_raw_*.parquet, pitcher_roles.csv 필요)
"""
import importlib
import os
import numpy as np
import pandas as pd
from backtest_common import load_pa

B30 = importlib.import_module("30_backtest_pitching_change")
GRID = [9, 11, 13, 15, 17, 19, 20, 22, 25, 30]
APP = {"마무리": 17, "중간계투": 20}
BUCKETS = [(0, 6), (7, 9), (10, 12), (13, 15), (16, 18), (19, 21), (22, 25), (26, 30), (31, 999)]


def load_roles():
    for p in ("pitcher_roles.csv", "../data/pitcher_roles.csv"):
        if os.path.exists(p):
            r = pd.read_csv(p)
            return dict(zip(r["mlbam_id"].astype(int), r["role"]))
    raise SystemExit("pitcher_roles.csv 가 없습니다. 09번을 먼저 실행하세요.")


def decision_points(pitch, roles):
    ev = B30.build_events(pitch)
    g = ev.groupby(["game_pk", "fielding_team"], sort=False)
    ev["prev_p"] = g["pitcher"].shift(1)
    ev["prev_end"] = g["pitches_end"].shift(1)
    ev["prev_inn"] = g["inning"].shift(1)
    ev["prev_top"] = g["top"].shift(1)
    ev["first_p"] = g["pitcher"].transform("first")
    d = ev[ev["prev_p"].notna()].copy()
    d = d[d["prev_p"] != d["first_p"]]                       # 내려갈 투수가 선발이 아닌 경우만
    d["role"] = d["prev_p"].astype(int).map(roles)
    d = d[d["role"].isin(["마무리", "중간계투"])]
    d["pulled"] = (d["pitcher"] != d["prev_p"]).astype(int)
    d["pitches"] = d["prev_end"].astype(int)
    d["new_inn"] = ((d["inning"] != d["prev_inn"]) | (d["top"] != d["prev_top"])).astype(int)
    d["season"] = pd.to_datetime(d["game_date"]).dt.year
    return d


def stats(d, T):
    f = d["pitches"] >= T
    n, k = int(f.sum()), int(d.loc[f, "pulled"].sum())
    base = d["pulled"].mean()
    prec = k / n if n else np.nan
    return dict(flag=f.mean(), prec=prec, lift=prec / base if n and base > 0 else np.nan,
                rec=k / d["pulled"].sum() if d["pulled"].sum() else np.nan)


def report(d, role):
    s = d[d["role"] == role]
    print(f"\n{'=' * 60}\n[{role}] 판단 시점 {len(s):,}개, 실제 교체 {int(s['pulled'].sum()):,}회 ({s['pulled'].mean():.1%}), 앱 기준 {APP[role]}구")
    print("  [1] 구수 구간별 교체율")
    for lo, hi in BUCKETS:
        b = s[(s["pitches"] >= lo) & (s["pitches"] <= hi)]
        if len(b) >= 30:
            print(f"      {lo:>2}~{(str(hi) if hi < 999 else '+'):<3}구  n={len(b):>6,}  교체율 {b['pulled'].mean():.1%}")
    print("  [2] 기준별 지표 (구수 ≥ T)")
    print(f"      {'T':>3}{'검토비율':>9}{'정밀도':>8}{'리프트':>8}{'재현율':>8}")
    for T in GRID:
        r = stats(s, T)
        mark = " ← 앱" if T == APP[role] else ""
        print(f"      {T:>3}{r['flag']:>9.1%}{r['prec']:>8.1%}{r['lift']:>7.2f}x{r['rec']:>8.1%}{mark}")
    print("  [3] 시즌별 리프트 (구수 ≥ T)")
    seasons = sorted(s["season"].unique())
    print("      T  " + "".join(f"{y:>8}" for y in seasons))
    for T in GRID:
        print(f"      {T:>3}" + "".join(f"{stats(s[s['season'] == y], T)['lift']:>7.2f}x" for y in seasons))
    print("  [4] 새 이닝 시작 / 이닝 도중 (구수 ≥ T)")
    for lab, m in (("새 이닝 시작", s["new_inn"] == 1), ("이닝 도중", s["new_inn"] == 0)):
        t = s[m]
        print(f"      {lab}: 판단 시점 {len(t):,}, 기준 교체율 {t['pulled'].mean():.1%}")
        for T in (13, 15, 17, 20, 25):
            r = stats(t, T)
            print(f"        T={T:>2}  검토 {r['flag']:>5.1%}  정밀도 {r['prec']:>5.1%}  리프트 {r['lift']:>5.2f}x  재현율 {r['rec']:>5.1%}")


def run():
    roles = load_roles()
    pitch, _ = load_pa()
    d = decision_points(pitch, roles)
    print(f"불펜 판단 시점 {len(d):,}개 (마무리 {int((d['role'] == '마무리').sum()):,} / 중간계투 {int((d['role'] == '중간계투').sum()):,})")
    for role in ("마무리", "중간계투"):
        report(d, role)


if __name__ == "__main__":
    run()
