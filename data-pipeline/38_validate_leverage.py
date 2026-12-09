"""
상황 중요도(LI) 표 검증 — Statcast 실제 승리확률 변화(delta_home_win_exp)와 비교
------------------------------------------------------------
23번 LI 표는 리그 평균 타석 확률로 모델 계산한 값이다. 실제 타석에서 승리확률이 얼마나 흔들렸는지와 맞는지 확인한다.

  · 실제 LI(상태별) = 그 상태 타석들의 평균 |Δ홈팀 승리확률| ÷ 전체 타석의 평균 |Δ홈팀 승리확률|   (Tango 의 LI 정의와 같음)
  · 모델 LI = src/data/leverage.json 에서 같은 상태(이닝·초/말·아웃·주자·점수차)를 조회

출력
  [1] 데이터 확인          [2] 앱 단계(보통·높음·매우 높음 …)별 모델 LI vs 실제 LI, 실제 변동 비중
  [3] 상태별 일치도(순위 상관·기울기)   [4] 이닝·아웃·주자·점수차 그룹별 편향(실제/모델)   [5] 가장 어긋난 상태

    python 38_validate_leverage.py
입력: statcast_raw_*.parquet (delta_home_win_exp 열 필요)
한계: Statcast 의 승리확률은 MLB 자체 모델 값(타자·투수 무관 평균 모델이라 비교 가능). 타석 단위 |ΔWE| 는 잡음이 커서 상태별 평균으로만 본다.
"""
import json
import os
import numpy as np
import pandas as pd
from backtest_common import load_pa

HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "..", "src", "data", "leverage.json")))
LI = np.array(T["li"], dtype=float)                       # [이닝-1][0 초/1 말][아웃][주자 비트][점수차+12]
IM, DM = T["inningMax"], T["diffMax"]
LEVELS = [(4.0, "매우 높음 (LI≥4.0)"), (2.0, "높음 (2.0≤LI<4.0)"), (0.85, "보통 (0.85≤LI<2.0)"), (0.387, "낮음 (0.39≤LI<0.85)"), (-1, "매우 낮음 (LI<0.39)")]

df, pa = load_pa()
print("[1] 데이터 확인")
wcols = [c for c in pa.columns if "win_exp" in c]
print("  승리확률 관련 열:", wcols)
if "delta_home_win_exp" not in pa.columns:
    raise SystemExit("  delta_home_win_exp 열이 없어 검증할 수 없습니다.")
for c in ("delta_home_win_exp", "home_score", "away_score", "inning", "outs_when_up", "on_1b", "on_2b", "on_3b"):
    pa[c] = pd.to_numeric(pa[c], errors="coerce")
pa = pa[pa["delta_home_win_exp"].notna() & pa["home_score"].notna() & pa["away_score"].notna() & pa["inning"].notna() & pa["outs_when_up"].notna()].copy()
pa = pa[pa["outs_when_up"].between(0, 2)]
print(f"  사용 타석 {len(pa):,} (승리확률 변화·점수·이닝 모두 있는 타석)")
pa["half"] = (pa["inning_topbot"].astype(str).str.lower() == "bot").astype(int)
pa["bases"] = pa["on_1b"].notna().astype(int) + 2 * pa["on_2b"].notna().astype(int) + 4 * pa["on_3b"].notna().astype(int)
pa["inn"] = pa["inning"].clip(1, IM).astype(int)
pa["diff"] = (pa["home_score"] - pa["away_score"]).clip(-DM, DM).astype(int)
pa["mli"] = LI[pa["inn"] - 1, pa["half"], pa["outs_when_up"].astype(int), pa["bases"], pa["diff"] + DM]
pa["absd"] = pa["delta_home_win_exp"].abs()
overall = pa["absd"].mean()
print(f"  전체 평균 |Δ승리확률| {overall:.4f}  (23번 모델의 기준값 0.0336 과 비교)")
pa["eli_pa"] = pa["absd"] / overall
GR = pa["eli_pa"].mean() / pa["mli"].mean()   # 전체 척도 차이(모델 LI 평균이 1이 아니면 1이 아님)
print(f"  모델 LI 평균(실제 타석 분포 기준) {pa['mli'].mean():.3f}  (1.0 에 가까우면 모델 척도가 실제와 같음) → 전체 척도 비 {GR:.2f}")

# [2] 앱 단계별
print("\n[2] 앱 상황 중요도 단계별: 타석 비중 · 모델 LI 평균 · 실제 LI(=평균|ΔWE|/전체평균) · 승리확률 변동 중 차지하는 비중")
tot_abs = pa["absd"].sum()
lo_prev = np.inf
print(f"  {'단계':<22}{'타석수':>9}{'비중':>7}{'모델LI':>8}{'실제LI':>8}{'변동비중':>9}")
for lo, name in LEVELS:
    m = (pa["mli"] >= lo) & (pa["mli"] < lo_prev)
    if m.sum():
        g = pa[m]
        print(f"  {name:<22}{len(g):9,d}{m.mean():7.1%}{g['mli'].mean():8.2f}{g['eli_pa'].mean():8.2f}{g['absd'].sum()/tot_abs:9.1%}")
    lo_prev = lo

# [3] 상태별 일치도
keys = ["inn", "half", "outs_when_up", "bases", "diff"]
st = pa.groupby(keys).agg(n=("absd", "size"), eli=("eli_pa", "mean"), mli=("mli", "first")).reset_index()
big = st[st["n"] >= 100].copy()
if len(big) == 0:
    raise SystemExit("  타석 100회 이상인 상태가 없어 [3]~[5]를 건너뜁니다.")
sp = big["mli"].rank().corr(big["eli"].rank())
w = big["n"].to_numpy()
slope = (w * big["mli"] * big["eli"]).sum() / (w * big["mli"] ** 2).sum()
pr = np.corrcoef(np.log(big["mli"].clip(lower=0.02)), np.log(big["eli"].clip(lower=0.02)))[0, 1]
print(f"\n[3] 상태별 일치도 (타석 100회 이상인 {len(big):,}개 상태, 전체 상태 {len(st):,}개 중)")
print(f"  순위 상관(Spearman) {sp:.3f} · 로그 상관 {pr:.3f} · 가중 기울기(실제 ≈ 기울기×모델, 1이면 일치) {slope:.2f}")
print(f"  평균 절대 로그비 |ln(실제/모델)| {np.average(np.abs(np.log(big['eli'].clip(lower=0.02) / big['mli'].clip(lower=0.02))), weights=w):.2f}  (0.2 이면 평균적으로 약 22% 차이)")

# [4] 그룹별 편향
def grp(title, col, bins=None, labels=None):
    g = pa.copy()
    if bins is not None:
        g["_g"] = pd.cut(g[col], bins, labels=labels, right=False)
    else:
        g["_g"] = g[col]
    print(f"  {title}: 그룹 · 타석수 · 모델LI · 실제LI · 실제/모델 · 상대(전체 척도 대비)")
    for k, x in g.groupby("_g", observed=True):
        if len(x):
            print(f"    {str(k):<10}{len(x):9,d}  {x['mli'].mean():6.2f}  {x['eli_pa'].mean():6.2f}  {x['eli_pa'].mean()/x['mli'].mean():5.2f}  {x['eli_pa'].mean()/x['mli'].mean()/GR:5.2f}")
print("\n[4] 그룹별 편향 (상대가 1보다 크면 그 그룹을 모델이 과소평가, 작으면 과대평가)")
grp("이닝", "inn", [1, 4, 7, 9, 13], ["1-3", "4-6", "7-8", "9+"])
grp("아웃", "outs_when_up")
grp("주자 상태(비트)", "bases")
pa["adiff"] = pa["diff"].abs()
grp("점수차 |홈−원정|", "adiff", [0, 1, 2, 3, 5, 99], ["0", "1", "2", "3-4", "5+"])

# [5] 가장 어긋난 상태
b2 = st[st["n"] >= 150].copy()
b2["ratio"] = b2["eli"] / b2["mli"].clip(lower=0.02)
b2["dev"] = np.abs(np.log(b2["ratio"].clip(lower=0.02)))
print("\n[5] 가장 어긋난 상태 (타석 150회 이상) — 이닝 · 초/말 · 아웃 · 주자비트 · 홈−원정 · 타석수 · 모델LI · 실제LI")
for _, r in b2.sort_values("dev", ascending=False).head(12).iterrows():
    print(f"  {int(r['inn']):2d}회 {'말' if r['half'] else '초'} {int(r['outs_when_up'])}아웃 주자{int(r['bases'])} 점수차{int(r['diff']):+d}  n={int(r['n']):5d}  모델 {r['mli']:.2f}  실제 {r['eli']:.2f}")
