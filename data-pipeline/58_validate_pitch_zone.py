"""
코스(존) 추천 검증 — "어느 구종을 어느 코스로" 의 순위가 실제 결과와 맞는가
------------------------------------------------------------
앱(src/pitchAdvice.js zoneAdvice)은 추천 구종을 정한 뒤, 그 투수가 그 구종을 6% 이상 던지는 존 중에서
  · 공격: 타자 존별 타구 질(타자 전체와 반반 섞음) × 투수가 그 존에 던지는 비율이 큰 존
  · 수비: 타자 존별 타구 질이 가장 낮은(약한) 존
을 먼저 보여준다. 39번 [D]는 '타자 존별 xwOBA' 값의 예측력만 봤고, 최종 순위(어느 존이 1순위인가)는 검증하지 않았다.

방법 (39번과 같은 시간 분할: 과거 75%로 표, 마지막 25%로 평가)
  · 과거: 타자 존별 xwOBA(존 투구 20개 이상, 타자 전체와 0.5:0.5), 투수의 구종별 존 분포(6% 이상, 스트라이크존 1~9만)
  · 평가: 검증 구간에 실제로 (타자, 투수, 구종)이 만난 문맥마다 앱이 1순위로 고른 존 vs 나머지 후보 존의 실제 결과
      공격 = 결과가 난 스윙당 기대 wOBA(헛스윙 0)  /  수비 = 투구당 기대 피해(인플레이 xwOBA ÷ 투구 수, 낮을수록 투수 유리)
  · 비교 기준: 공격은 '투수가 가장 자주 던지는 존'(타자 정보 없음), 수비는 '리그 평균 타구 질이 가장 낮은 존'(타자 정보 없음)
  · 오차는 타자(공격)·투수(수비) 단위 부트스트랩 1σ

실행:  python 58_validate_pitch_zone.py      (statcast_raw_*.parquet 필요, 인터넷 불필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags

MIN_ZONE_USAGE = 0.06
MIN_ZONE_N = 20
rng = np.random.default_rng(11)

print("데이터 로드…")
df, pa = load_pa()
c1, c2 = period_cuts(pa)
d = add_pitch_flags(df)
d = d[d["stand"].isin(["L", "R"]) & d["zone"].notna()].copy()
d["game_date"] = pd.to_datetime(d["game_date"])
d["zone"] = d["zone"].astype(int)
past = d[d["game_date"] < c2].copy()
test = d[d["game_date"] >= c2].copy()
for c in ("batter", "pitcher"):
    past[c] = past[c].astype("int64"); test[c] = test[c].astype("int64")
print(f"과거 투구 {len(past):,} · 검증 투구 {len(test):,}  (경계 {pd.Timestamp(c2).date()})")

# ---- 과거 표
pu = past.groupby(["pitcher", "pitch_type", "zone"])["w"].sum().reset_index(name="n")
pu["pct"] = pu["n"] / pu.groupby(["pitcher", "pitch_type"])["n"].transform("sum")
cand = pu[(pu["pct"] >= MIN_ZONE_USAGE) & pu["zone"].between(1, 9)][["pitcher", "pitch_type", "zone", "pct"]]

z9 = past[past["zone"].between(1, 9)]
zp = z9.groupby(["batter", "zone"])["w"].sum().rename("zp")
bip = z9[z9["bip"] == 1]
zx = bip.groupby(["batter", "zone"]).apply(lambda g: np.average(g["xw_bip"], weights=g["w"]), include_groups=False).rename("zx")
bz = pd.concat([zp, zx], axis=1).reset_index()
bz = bz[(bz["zp"] >= MIN_ZONE_N) & bz["zx"].notna()][["batter", "zone", "zx"]]
bo = bip.groupby("batter").apply(lambda g: np.average(g["xw_bip"], weights=g["w"]), include_groups=False).rename("bo").reset_index()
lgz = bip.groupby("zone").apply(lambda g: np.average(g["xw_bip"], weights=g["w"]), include_groups=False).rename("lz").reset_index()

# ---- 평가 문맥: 검증 구간에서 실제로 만난 (타자, 투수, 구종)
ctx = test[test["zone"].between(1, 9)].groupby(["batter", "pitcher", "pitch_type"]).size().reset_index(name="cn")
ctx = ctx.merge(cand, on=["pitcher", "pitch_type"])
ctx = ctx.merge(bo, on="batter", how="inner").merge(bz, on=["batter", "zone"], how="left").merge(lgz, on="zone", how="left")
ctx["known"] = ctx["zx"].notna()
ctx["adj"] = np.where(ctx["known"], 0.5 * ctx["zx"] + 0.5 * ctx["bo"], ctx["bo"])
KEY = ["batter", "pitcher", "pitch_type"]
cnt = ctx.groupby(KEY)["zone"].transform("size")
ctx = ctx[cnt >= 2].copy()          # 후보 존이 2개 이상일 때만 순위가 의미 있음
print(f"평가 문맥 {ctx.groupby(KEY).ngroups:,}개 · 후보 존 행 {len(ctx):,}")

# ---- 실제 결과 (존별)
test["dec_a"] = (test["whiff"] + test["bip"]).astype(float)
test["xw_dec"] = np.where(test["dec_a"] > 0, test["xw_bip"], 0.0)
act = test.groupby(KEY + ["zone"]).agg(dec=("dec_a", "sum"), xw=("xw_dec", "sum"), dmg=("xw_bip", "sum"), npit=("w", "size")).reset_index()


def top1(c, score, ascending):
    c = c.copy(); c["_s"] = score
    c["cat"] = np.where(c.groupby(KEY)["_s"].rank(ascending=ascending, method="first") <= 1, "top", "rest")
    return c.merge(act, on=KEY + ["zone"], how="left").fillna({"dec": 0, "xw": 0, "dmg": 0, "npit": 0})


def gap(c, cluster, num, den, B=200):
    g = c.groupby([cluster, "cat"])[[num, den]].sum().reset_index()
    ids = g[cluster].unique(); piv = {k: g[g["cat"] == k].set_index(cluster) for k in ("top", "rest")}
    def f(sel):
        r = []
        for k in ("top", "rest"):
            s = piv[k].reindex(sel).fillna(0); r.append(s[num].sum() / max(s[den].sum(), 1e-9))
        return r
    t0, r0 = f(ids)
    gs = [(lambda x: x[0] - x[1])(f(rng.choice(ids, size=len(ids), replace=True))) for _ in range(B)]
    return t0, r0, float(np.std(gs))


print("\n[공격] 1순위 존(타자가 강하고 투수가 자주 오는 존) vs 나머지 후보 존 — 결과가 난 스윙당 기대 wOBA (클수록 좋음)")
app_o = top1(ctx, ctx["adj"] * ctx["pct"], False)
base_o = top1(ctx, ctx["pct"], False)
for label, c in (("앱(타자 존 × 투수 비율)", app_o), ("기준: 투수가 가장 자주 던지는 존", base_o)):
    t0, r0, se = gap(c, "batter", "xw", "dec")
    print(f"  {label:<30} 1순위 {t0:.3f} (결과 스윙 {int(c[c.cat=='top']['dec'].sum()):,}) · 나머지 {r0:.3f} (결과 스윙 {int(c[c.cat=='rest']['dec'].sum()):,}) · 차이 {t0-r0:+.3f} ± {se:.3f}")
k = app_o[app_o["known"]]
if len(k):
    kk = k.groupby(KEY)["known"].transform("all")
    s = k[kk]
    if len(s):
        t0, r0, se = gap(s, "batter", "xw", "dec")
        print(f"  앱, 후보 존 전부에 타자 존별 기록이 있는 문맥만       차이 {t0-r0:+.3f} ± {se:.3f}  (문맥 {s.groupby(KEY).ngroups:,}개)")

print("\n[수비] 1순위 존(타자가 가장 약한 존) vs 나머지 후보 존 — 투구당 기대 피해 (낮을수록 투수 유리, 차이는 음수가 정답)")
app_d = top1(ctx, ctx["adj"], True)
base_d = top1(ctx, ctx["lz"], True)
for label, c in (("앱(타자 존별 타구 질 최저)", app_d), ("기준: 리그 평균 타구 질 최저 존", base_d)):
    t0, r0, se = gap(c, "pitcher", "dmg", "npit")
    print(f"  {label:<30} 1순위 {t0:.4f} (투구 {int(c[c.cat=='top']['npit'].sum()):,}) · 나머지 {r0:.4f} (투구 {int(c[c.cat=='rest']['npit'].sum()):,}) · 차이 {t0-r0:+.4f} ± {se:.4f}")
print("\n끝. (앱이 기준보다 차이가 크고 오차 밖이면 타자 존별 정보가 순위에 실제로 도움이 된다.)")
