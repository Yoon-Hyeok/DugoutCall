"""
코스(존 안) 순위를 득점가치로 다시 검증 — 58·59번은 인플레이 타구 지표만 썼다
------------------------------------------------------------
후보는 존 안(1~9) 중 투수가 그 구종을 6% 이상 던지는 존. 지표는 그 존에 실제로 던진 투구의 평균 delta_run_exp
(타자 팀 기준. 공격은 클수록, 수비는 작을수록 좋음 — 볼·스트라이크·타구 결과 포함).
순위 방식
  LG      존별 리그 타구 질 (현재 앱)         수비: 낮은 존 / 공격: 높은 존
  APP0    이전 앱: 0.5*타자 존 xwOBA + 0.5*타자 전체 (공격은 × 투수 비율)
  SH(K)   리그 값 + 타자 전체 차이 + n/(n+K)*타자 존 편차 (K=40, 160)
  USE     투수가 가장 자주 던지는 존 (공격은 비율 큰 순, 수비도 같은 존)
출력: (1순위 평균 − 나머지 평균) ± 투수(수비)/타자(공격) 단위 부트스트랩 1σ
실행:  python 61_validate_zone_runvalue.py
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags

MIN_ZONE_USAGE = 0.06
rng = np.random.default_rng(9)
print("데이터 로드…")
df, pa = load_pa()
if "delta_run_exp" not in df.columns:
    raise SystemExit("delta_run_exp 열이 원본 데이터에 없어 실행할 수 없습니다.")
c1, c2 = period_cuts(pa)
d = add_pitch_flags(df)
d = d[d["zone"].notna() & d["delta_run_exp"].notna()].copy()
d["game_date"] = pd.to_datetime(d["game_date"]); d["zone"] = d["zone"].astype(int)
d["dre"] = pd.to_numeric(d["delta_run_exp"], errors="coerce")
for c in ("batter", "pitcher"):
    d[c] = d[c].astype("int64")
past = d[d["game_date"] < c2]; test = d[d["game_date"] >= c2]
print(f"과거 투구 {len(past):,} · 검증 투구 {len(test):,}")

z9 = past[past["zone"].between(1, 9)]; bip = z9[z9["bip"] == 1]
wavg = lambda g: np.average(g["xw_bip"], weights=g["w"])
lz = bip.groupby("zone").apply(wavg, include_groups=False).rename("lz").reset_index()
lgo = float(np.average(bip["xw_bip"], weights=bip["w"]))
bo = bip.groupby("batter").apply(wavg, include_groups=False).rename("bo").reset_index()
bz = pd.concat([bip.groupby(["batter", "zone"]).apply(wavg, include_groups=False).rename("zx"),
                bip.groupby(["batter", "zone"])["w"].sum().rename("zn")], axis=1).reset_index()
pu = past.groupby(["pitcher", "pitch_type", "zone"])["w"].sum().reset_index(name="n")
pu["pct"] = pu["n"] / pu.groupby(["pitcher", "pitch_type"])["n"].transform("sum")
cand = pu[(pu["pct"] >= MIN_ZONE_USAGE) & pu["zone"].between(1, 9)][["pitcher", "pitch_type", "zone", "pct"]]

KEY = ["batter", "pitcher", "pitch_type"]
ctx = test[test["zone"].between(1, 9)].groupby(KEY).size().reset_index(name="cn")
ctx = ctx.merge(cand, on=["pitcher", "pitch_type"]).merge(bo, on="batter").merge(bz, on=["batter", "zone"], how="left").merge(lz, on="zone", how="left")
ctx = ctx[ctx.groupby(KEY)["zone"].transform("size") >= 2].reset_index(drop=True)
ctx["zn"] = ctx["zn"].fillna(0.0); ctx["zx"] = ctx["zx"].fillna(ctx["bo"])
dev = (ctx["zx"] - ctx["bo"]) - (ctx["lz"] - lgo)
lvl = ctx["lz"] + (ctx["bo"] - lgo)
sh = lambda K: lvl + ctx["zn"] / (ctx["zn"] + K) * dev
act = test.groupby(KEY + ["zone"]).agg(s=("dre", "sum"), k=("dre", "size")).reset_index()
print(f"평가 문맥 {ctx.groupby(KEY).ngroups:,}개")


def gap(score, ascending, cluster):
    c = ctx.copy(); c["_s"] = score
    c["cat"] = np.where(c.groupby(KEY)["_s"].rank(ascending=ascending, method="first") <= 1, "top", "rest")
    c = c.merge(act, on=KEY + ["zone"], how="left").fillna({"s": 0, "k": 0})
    g = c.groupby([cluster, "cat"])[["s", "k"]].sum().reset_index()
    ids = g[cluster].unique(); piv = {k: g[g["cat"] == k].set_index(cluster) for k in ("top", "rest")}
    def f(sel):
        t, r = [piv[k].reindex(sel).fillna(0) for k in ("top", "rest")]
        return t["s"].sum() / max(t["k"].sum(), 1) - r["s"].sum() / max(r["k"].sum(), 1)
    return f(ids), float(np.std([f(rng.choice(ids, size=len(ids), replace=True)) for _ in range(200)]))


app0 = 0.5 * ctx["zx"] + 0.5 * ctx["bo"]
print("\n[수비] 1순위 − 나머지 (투구당 득점가치, 음수일수록 투수 유리)")
for name, s, asc in (("LG 리그 존 값 (현재 앱)", ctx["lz"], True), ("APP0 이전 앱", app0, True), ("SH K=40", sh(40), True),
                     ("SH K=160", sh(160), True), ("USE 가장 자주 던지는 존", ctx["pct"], False)):
    b, se = gap(s, asc, "pitcher"); print(f"  {name:<26} {b:+.4f} ± {se:.4f}")
print("\n[공격] 1순위 − 나머지 (투구당 득점가치, 클수록 타자 유리)")
for name, s in (("LG 리그 존 값 (현재 앱)", ctx["lz"]), ("APP0 이전 앱 (× 투수 비율)", app0 * ctx["pct"]), ("SH K=40", sh(40)),
                ("SH K=160", sh(160)), ("USE 투수 비율 큰 존", ctx["pct"])):
    b, se = gap(s, False, "batter"); print(f"  {name:<26} {b:+.4f} ± {se:.4f}")
print("\n끝. 현재 앱(LG)이 다른 방식보다 같거나 낫고 방향이 맞으면 코스 순위는 득점가치로도 유효하다.")
