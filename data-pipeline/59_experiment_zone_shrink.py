"""
코스(존) 순위 개선 실험 — 58번에서 '타자 존별 값을 섞은 앱 방식이 리그 평균 존 순위보다 약하다'고 나온 것을 고칠 수 있는지 본다.
후보 점수(모두 과거 75%로 계산, 마지막 25%로 평가. 58번과 같은 문맥·지표):
  APP      앱 현재 방식  0.5*타자 존 xwOBA + 0.5*타자 전체
  LG       리그 평균 존 값만 (타자 정보 없음)
  LG+LV    리그 존 값 + 타자 전체 수준 차이
  SH(K)    LG+LV + n/(n+K) * (타자의 존 편차 − 리그의 존 편차)   (n = 그 존 인플레이 타구 수, K = 수축 강도; K 클수록 리그 쪽)
수비는 '투구당' 피해(인플레이가 아닌 투구도 분모에 포함)로 평가하므로 리그 존 값도 투구당(LGP) 버전을 추가로 비교한다.
공격은 투수 비율을 곱한 순위(앱 방식)와 곱하지 않은 순위를 모두 본다.
실행:  python 59_experiment_zone_shrink.py
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags

MIN_ZONE_USAGE = 0.06
KS = (10, 20, 40, 80, 160)
rng = np.random.default_rng(11)

print("데이터 로드…")
df, pa = load_pa()
c1, c2 = period_cuts(pa)
d = add_pitch_flags(df)
d = d[d["stand"].isin(["L", "R"]) & d["zone"].notna()].copy()
d["game_date"] = pd.to_datetime(d["game_date"]); d["zone"] = d["zone"].astype(int)
past = d[d["game_date"] < c2].copy(); test = d[d["game_date"] >= c2].copy()
for c in ("batter", "pitcher"):
    past[c] = past[c].astype("int64"); test[c] = test[c].astype("int64")
print(f"과거 투구 {len(past):,} · 검증 투구 {len(test):,}")

pu = past.groupby(["pitcher", "pitch_type", "zone"])["w"].sum().reset_index(name="n")
pu["pct"] = pu["n"] / pu.groupby(["pitcher", "pitch_type"])["n"].transform("sum")
cand = pu[(pu["pct"] >= MIN_ZONE_USAGE) & pu["zone"].between(1, 9)][["pitcher", "pitch_type", "zone", "pct"]]

z9 = past[past["zone"].between(1, 9)]
bip = z9[z9["bip"] == 1]
wavg = lambda g: np.average(g["xw_bip"], weights=g["w"])
zx = bip.groupby(["batter", "zone"]).apply(wavg, include_groups=False).rename("zx")
zn = bip.groupby(["batter", "zone"])["w"].sum().rename("zn")
bz = pd.concat([zx, zn], axis=1).reset_index()
bo = bip.groupby("batter").apply(wavg, include_groups=False).rename("bo").reset_index()
lgz = bip.groupby("zone").apply(wavg, include_groups=False).rename("lz").reset_index()
lgo = float(np.average(bip["xw_bip"], weights=bip["w"]))
lgp = (z9.assign(x=z9["xw_bip"] * z9["w"]).groupby("zone")["x"].sum() / z9.groupby("zone")["w"].sum()).rename("lzp").reset_index()

ctx = test[test["zone"].between(1, 9)].groupby(["batter", "pitcher", "pitch_type"]).size().reset_index(name="cn")
ctx = ctx.merge(cand, on=["pitcher", "pitch_type"]).merge(bo, on="batter").merge(bz, on=["batter", "zone"], how="left")
ctx = ctx.merge(lgz, on="zone", how="left").merge(lgp, on="zone", how="left")
KEY = ["batter", "pitcher", "pitch_type"]
ctx = ctx[ctx.groupby(KEY)["zone"].transform("size") >= 2].copy()
ctx["zn"] = ctx["zn"].fillna(0.0)
ctx["zx"] = ctx["zx"].fillna(ctx["bo"])
dev = (ctx["zx"] - ctx["bo"]) - (ctx["lz"] - lgo)
lvl = ctx["lz"] + (ctx["bo"] - lgo)
print(f"평가 문맥 {ctx.groupby(KEY).ngroups:,}개")

test["dec_a"] = (test["whiff"] + test["bip"]).astype(float)
test["xw_dec"] = np.where(test["dec_a"] > 0, test["xw_bip"], 0.0)
act = test.groupby(KEY + ["zone"]).agg(dec=("dec_a", "sum"), xw=("xw_dec", "sum"), dmg=("xw_bip", "sum"), npit=("w", "size")).reset_index()


def evaluate(score, ascending, cluster, num, den, B=200):
    c = ctx.copy(); c["_s"] = score
    c["cat"] = np.where(c.groupby(KEY)["_s"].rank(ascending=ascending, method="first") <= 1, "top", "rest")
    c = c.merge(act, on=KEY + ["zone"], how="left").fillna({"dec": 0, "xw": 0, "dmg": 0, "npit": 0})
    g = c.groupby([cluster, "cat"])[[num, den]].sum().reset_index()
    ids = g[cluster].unique(); piv = {k: g[g["cat"] == k].set_index(cluster) for k in ("top", "rest")}
    def f(sel):
        r = [piv[k].reindex(sel).fillna(0) for k in ("top", "rest")]
        return r[0][num].sum() / max(r[0][den].sum(), 1e-9) - r[1][num].sum() / max(r[1][den].sum(), 1e-9)
    base = f(ids)
    se = float(np.std([f(rng.choice(ids, size=len(ids), replace=True)) for _ in range(B)]))
    return base, se


def sh(K): return lvl + ctx["zn"] / (ctx["zn"] + K) * dev

print("\n[수비] 1순위(가장 약한 존) − 나머지, 투구당 기대 피해 (음수일수록 좋음)")
cands = {"APP (앱 현재)": ctx["bo"] * 0 + (0.5 * ctx["zx"] + 0.5 * ctx["bo"]), "LG 리그 존 값(인플레이)": ctx["lz"],
         "LGP 리그 존 값(투구당)": ctx["lzp"], "LG+LV": lvl}
for K in KS: cands[f"SH K={K}"] = sh(K)
for name, s in cands.items():
    b, se = evaluate(s, True, "pitcher", "dmg", "npit")
    print(f"  {name:<24} {b:+.4f} ± {se:.4f}")

print("\n[공격] 1순위 − 나머지, 결과가 난 스윙당 기대 wOBA (클수록 좋음)")
cands = {"APP (앱 현재, ×투수 비율)": (0.5 * ctx["zx"] + 0.5 * ctx["bo"]) * ctx["pct"], "투수 비율만": ctx["pct"],
         "LG 리그 존 값": ctx["lz"], "LG+LV": lvl}
for K in KS: cands[f"SH K={K}"] = sh(K)
for K in (40, 160): cands[f"SH K={K} × 투수 비율"] = sh(K) * ctx["pct"]
for name, s in cands.items():
    b, se = evaluate(s, False, "batter", "xw", "dec")
    print(f"  {name:<24} {b:+.4f} ± {se:.4f}")
print("\n끝. 수비는 음수, 공격은 양수가 클수록 좋다. 리그 값(LG/LGP)보다 SH 가 나으면 타자 존 정보가 도움이 되는 K 를 찾은 것이다.")
