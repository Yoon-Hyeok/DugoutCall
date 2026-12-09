"""
수비 코스 추천에 '존 밖(11~14)'을 넣어도 되는가 — 투구당 실제 득점가치(delta_run_exp)로 검증
------------------------------------------------------------
58·59번의 수비 지표는 '인플레이 타구의 기대 wOBA ÷ 투구수'라 존 밖 투구의 볼 비용(볼넷·불리한 카운트)이 빠져 있다.
존 밖은 타구 질이 가장 낮게 나오므로(league_zone.csv 0.27~0.29 vs 존 안 0.34~0.43) 앱의 새 순위는 3볼이 아니면 존 밖을 1순위로 낼 가능성이 크다.
이 스크립트는 각 투구의 실제 득점가치(delta_run_exp, 타자 팀 기준, 낮을수록 투수 유리 — 볼·스트라이크·타구 결과를 모두 포함)로 비교한다.

비교 (같은 문맥 = 타자·투수·구종, 후보 존 = 투수가 그 구종을 6% 이상 던지는 존, 후보 2개 이상)
  A  앱 순위: 존별 리그 타구 질이 가장 낮은 존 (존 밖 11~14 포함)
  B  존 안(1~9)만 후보로 한 같은 순위
  C  기준: 투수가 가장 자주 던지는 존
각각 1순위 존의 평균 득점가치 − 나머지 후보 존의 평균 (음수일수록 1순위가 투수에게 좋음), 투수 단위 부트스트랩 1σ.

실행:  python 60_validate_zone_outside.py      (statcast_raw_*.parquet 필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags

MIN_ZONE_USAGE = 0.06
rng = np.random.default_rng(5)
print("데이터 로드…")
df, pa = load_pa()
if "delta_run_exp" not in df.columns:
    raise SystemExit("delta_run_exp 열이 원본 데이터에 없어 실행할 수 없습니다.")
c1, c2 = period_cuts(pa)
d = add_pitch_flags(df)
d = d[d["zone"].notna() & d["delta_run_exp"].notna()].copy()
d["game_date"] = pd.to_datetime(d["game_date"]); d["zone"] = d["zone"].astype(int)
d["dre"] = pd.to_numeric(d["delta_run_exp"], errors="coerce")
past = d[d["game_date"] < c2]; test = d[d["game_date"] >= c2].copy()
for c in ("batter", "pitcher"):
    test[c] = test[c].astype("int64")
print(f"과거 투구 {len(past):,} · 검증 투구 {len(test):,}")

lg = pd.read_csv("../data/league_zone.csv").set_index("zone")["xwoba"]
pu = past.groupby(["pitcher", "pitch_type", "zone"])["w"].sum().reset_index(name="n")
pu["pct"] = pu["n"] / pu.groupby(["pitcher", "pitch_type"])["n"].transform("sum")
pu["pitcher"] = pu["pitcher"].astype("int64")
cand = pu[(pu["pct"] >= MIN_ZONE_USAGE) & pu["zone"].isin(lg.index)].copy()
cand["lz"] = cand["zone"].map(lg)

KEY = ["batter", "pitcher", "pitch_type"]
ctx = test.groupby(KEY).size().reset_index(name="cn").merge(cand, on=["pitcher", "pitch_type"])
act = test.groupby(KEY + ["zone"]).agg(s=("dre", "sum"), k=("dre", "size")).reset_index()


def run(frame, score, ascending):
    c = frame.copy(); c["_s"] = score.loc[c.index]
    c = c[c.groupby(KEY)["zone"].transform("size") >= 2]
    c["cat"] = np.where(c.groupby(KEY)["_s"].rank(ascending=ascending, method="first") <= 1, "top", "rest")
    c = c.merge(act, on=KEY + ["zone"], how="left").fillna({"s": 0, "k": 0})
    g = c.groupby(["pitcher", "cat"])[["s", "k"]].sum().reset_index()
    ids = g["pitcher"].unique(); piv = {k: g[g["cat"] == k].set_index("pitcher") for k in ("top", "rest")}
    def f(sel):
        t, r = [piv[k].reindex(sel).fillna(0) for k in ("top", "rest")]
        return t["s"].sum() / max(t["k"].sum(), 1) - r["s"].sum() / max(r["k"].sum(), 1)
    se = float(np.std([f(rng.choice(ids, size=len(ids), replace=True)) for _ in range(200)]))
    top_out = float((c[c.cat == "top"]["zone"] >= 11).mean())
    return f(ids), se, int(c[c.cat == "top"]["k"].sum()), top_out, c.groupby(KEY).ngroups


print("\n1순위 존 − 나머지 후보 존, 투구당 득점가치(delta_run_exp, 음수일수록 투수에게 좋음)")
inz = ctx[ctx["zone"] <= 9]
for label, frame, score, asc in (
    ("A 앱 순위(존 밖 포함)", ctx, ctx["lz"], True),
    ("B 존 안(1~9)만", inz, inz["lz"], True),
    ("C 기준: 가장 자주 던지는 존", ctx, ctx["pct"], False),
):
    b, se, k, out, ng = run(frame, score, asc)
    print(f"  {label:<26} {b:+.4f} ± {se:.4f}  (1순위 투구 {k:,} · 1순위가 존 밖인 비율 {out:.0%} · 문맥 {ng:,})")
print("\n끝. A 가 B 보다 나쁘거나(덜 음수) 오차 밖이면 수비 코스 추천에서 존 밖을 빼야 한다.")
