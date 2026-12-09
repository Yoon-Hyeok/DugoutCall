"""
투구 추천 지수의 구종 단위 검증 — 공격(노릴 공/참을 공)·수비(던질 공/피할 공) 모두, 시간 분할 백테스트
------------------------------------------------------------
39번과 같은 분할(과거 75%로 표를 만들고 마지막 25%의 실제 투구로 평가)·같은 앱 로직(src/pitchAdvice.js)을 쓰되,
평균 한 숫자 대신 '구종별로' 앱의 순위가 실제와 맞는지 봅니다.

[1] 공격 모드: 앱이 고른 '노릴 공'의 실제 스윙당 가치 vs '참을 공' — 전체와 구종별 (결과가 난 스윙 기준: 헛스윙=0, 인플레이=기대 wOBA)
    · 2스트라이크·풀카운트는 앱이 파울 가치를 따로 넣어 계산하므로 여기선 제외(39번과 동일)
[2] 수비 모드: 앱이 고른 '던질 공'(투구당 기대 피해 낮은 3개) vs '피할 공'(가장 높은 1개)의 실제 투구당 기대 피해 — 전체와 구종별
    · 투구당 기대 피해 = 인플레이 타구의 기대 wOBA를 투구 수로 나눈 값 (헛스윙·볼·파울은 0). 상황(주자·아웃) 보정은 제외
[3] 지수 보정: 구종별로 '앱이 말한 지수' 구간과 '실제 지수' 비교 + 기울기(1이면 지수 차이를 정확히 반영, 1보다 작으면 과대)

오차는 타자(공격)·투수(수비) 단위 부트스트랩 1σ. 개인화(타자·투수 반영)와 리그 평균만 쓴 경우를 나란히 봅니다.

실행:  python 53_validate_pitch_by_type.py      (statcast_raw_*.parquet 필요, 인터넷 불필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags, BUCKETS

# ---- 앱(src/pitchAdvice.js)과 같은 상수
SHRINK_MIX = 60
SHRINK_METRIC = {"dmg": 250, "whiff": 120, "gb": 150, "air": 150, "k": 600, "bip": 150, "swing": 120}
MIN_USAGE_FOR_PICK = 0.03
TWO_STRIKE = {"two_strike", "full"}
MET = ["swing", "whiff", "bip", "gb", "air", "k", "dmg"]
FLAG = {"swing": "swing", "whiff": "whiff", "bip": "bip", "gb": "gb", "air": "air", "k": "k_end", "dmg": "xw_bip"}
MIN_TYPE_SWINGS = 300      # 구종별 표에 넣는 최소 '결과 스윙' 수(공격)
MIN_TYPE_PITCHES = 1500    # 구종별 표에 넣는 최소 투구 수(수비)
KEY = ["batter", "pitcher", "stand", "bucket"]
rng = np.random.default_rng(42)

print("데이터 로드…")
df, pa = load_pa()
c1, c2 = period_cuts(pa)
d = add_pitch_flags(df)
d = d[d["stand"].isin(["L", "R"])].copy()
d["game_date"] = pd.to_datetime(d["game_date"])
past = d[d["game_date"] < c2].copy()
test = d[d["game_date"] >= c2].copy()
for c in ("batter", "pitcher"):
    past[c] = past[c].astype("int64"); test[c] = test[c].astype("int64")
print(f"과거 투구 {len(past):,} · 검증(P3) 투구 {len(test):,}  (경계 {pd.Timestamp(c2).date()})")


def wsum(x, by, cols):
    t = x[by + ["w"]].copy()
    for c in cols:
        t[c] = x[c] * x["w"]
    return t.groupby(by)[["w"] + cols].sum().reset_index()


def rates(x, by):
    s = wsum(x, by, [FLAG[m] for m in MET])
    o = s[by + ["w"]].rename(columns={"w": "n"}).copy()
    for m in MET:
        o[m] = s[FLAG[m]] / s["w"]
    return o


lgAll = rates(past, ["pitch_type"]).set_index("pitch_type")
lgBk = rates(past, ["bucket", "pitch_type"]).set_index(["bucket", "pitch_type"])
bat = rates(past, ["batter", "pitch_type"]).set_index(["batter", "pitch_type"])
pit = rates(past, ["pitcher", "pitch_type"]).set_index(["pitcher", "pitch_type"])


def attach(t, ent, key, tag, k_map):
    j = t[key].merge(ent.reset_index(), on=key, how="left", suffixes=("", "_e"))
    n = j["n"].fillna(0).to_numpy()
    for m in MET:
        la = t["pitch_type"].map(lgAll[m]).to_numpy()
        e = np.where(np.isnan(j[m].to_numpy()), 0, j[m].to_numpy())
        r = (n * e + k_map[m] * la) / (n + k_map[m])
        t[f"{tag}_{m}"] = np.where(la > 0, r / np.where(la > 0, la, 1), 1.0)
    return t


# ---- 예상 구종 비율(앱과 같은 방식: 레퍼토리×카운트 쏠림 사전분포 + 셀 수축 K=60)
ars = past.groupby(["pitcher", "pitch_type"])["w"].sum().reset_index(name="an")
lgA = past.groupby("pitch_type")["w"].sum(); lgA = lgA / lgA.sum()
lgBm = past.groupby(["bucket", "pitch_type"])["w"].sum().reset_index(name="n")
lgBm["s"] = lgBm["n"] / lgBm.groupby("bucket")["n"].transform("sum")
types = sorted(past["pitch_type"].unique()); T = {t: i for i, t in enumerate(types)}
bidx = {b: i for i, b in enumerate(BUCKETS)}
lgB_m = np.zeros((len(BUCKETS), len(types)))
for r in lgBm.itertuples():
    lgB_m[bidx[r.bucket], T[r.pitch_type]] = r.s
lgA_v = np.array([lgA.get(t, 0.0) for t in types])
tilt = np.divide(lgB_m, lgA_v[None, :], out=np.ones_like(lgB_m), where=lgA_v[None, :] > 0)
cell = past.groupby(["pitcher", "stand", "bucket", "pitch_type"])["w"].sum().reset_index(name="cn_")

ctx = test.groupby(KEY).size().reset_index(name="cn")
ctx = ctx.merge(ars, on="pitcher")
ctx["bidx"] = ctx["bucket"].map(bidx); ctx["ti"] = ctx["pitch_type"].map(T)
ctx = ctx.dropna(subset=["ti"]).copy(); ctx["ti"] = ctx["ti"].astype(int)
atot = ctx.groupby(KEY)["an"].transform("sum")
ctx["pr"] = ctx["an"] / atot * tilt[ctx["bidx"].to_numpy(), ctx["ti"].to_numpy()]
ctx["pr"] = ctx["pr"] / ctx.groupby(KEY)["pr"].transform("sum")
ctx = ctx.merge(cell, on=["pitcher", "stand", "bucket", "pitch_type"], how="left")
ctx["cn_"] = ctx["cn_"].fillna(0)
ctx["celln"] = ctx.groupby(KEY)["cn_"].transform("sum")
ctx["p"] = (ctx["cn_"] + SHRINK_MIX * ctx["pr"]) / (ctx["celln"] + SHRINK_MIX)
ctx["p"] = ctx["p"] / ctx.groupby(KEY)["p"].transform("sum")


def with_values(c, personal):
    c = c.copy()
    idxc = pd.MultiIndex.from_frame(c[["bucket", "pitch_type"]])
    lgv = {}
    for m in MET:
        base = lgBk[m].reindex(idxc).to_numpy()
        lgv[m] = np.where(np.isnan(base), c["pitch_type"].map(lgAll[m]).to_numpy(), base)
    tmp = c[["pitch_type", "batter", "pitcher"]].copy()
    if personal:
        tmp = attach(tmp, bat, ["batter", "pitch_type"], "rb", SHRINK_METRIC)
        tmp = attach(tmp, pit, ["pitcher", "pitch_type"], "rp", SHRINK_METRIC)
    mm = {m: lgv[m] * (tmp[f"rb_{m}"].to_numpy() * tmp[f"rp_{m}"].to_numpy() if personal else 1.0) for m in MET}
    c["dmg"] = mm["dmg"]
    c["pdec"] = mm["whiff"] + mm["bip"]
    c["swv"] = mm["dmg"] / np.maximum(c["pdec"], 0.03)
    return c


# ---- 실제 결과 (검증 구간)
test["dec_a"] = (test["whiff"] + test["bip"]).astype(float)
test["xw_dec"] = np.where(test["dec_a"] > 0, test["xw_bip"], 0.0)
ag = test.groupby(KEY + ["pitch_type"]).agg(dec=("dec_a", "sum"), xw=("xw_dec", "sum"), dmg_sum=("xw_bip", "sum"), npit=("w", "size")).reset_index()


def boot_gap(c, cluster, num, den, a, b, B=200):
    """cat==a 와 cat==b 의 num/den 비율 차이(a-b)와 cluster(타자/투수) 단위 부트스트랩 1σ"""
    g = c.groupby([cluster, "cat"])[[num, den]].sum().reset_index()
    ids = g[cluster].unique()
    piv = {k: g[g["cat"] == k].set_index(cluster) for k in (a, b)}
    def gap(sel):
        r = []
        for k in (a, b):
            s = piv[k].reindex(sel).fillna(0)
            r.append(s[num].sum() / max(s[den].sum(), 1e-9))
        return r
    x0, y0 = gap(ids)
    if len(ids) < 5:
        return x0, y0, np.nan
    gs = []
    for _ in range(B):
        x, y = gap(rng.choice(ids, size=len(ids), replace=True)); gs.append(x - y)
    return x0, y0, float(np.std(gs))


# =====================================================================
# [1] 공격 모드 — 노릴 공 / 참을 공
# =====================================================================
off = ctx[~ctx["bucket"].isin(TWO_STRIKE)].copy()


def pick_offense(personal):
    c = with_values(off, personal)
    c["wt"] = c["p"] * c["pdec"]
    grp = [c[k] for k in KEY]
    vbar = (c["wt"] * c["swv"]).groupby(grp).transform("sum") / c["wt"].groupby(grp).transform("sum").replace(0, np.nan)
    c["edge"] = c["swv"] - vbar
    c["ratio"] = c["swv"] / vbar
    c["cand"] = c["p"] >= MIN_USAGE_FOR_PICK
    c["look_s"] = np.where(c["cand"] & (c["edge"] > 0), c["p"] * c["edge"], -np.inf)
    c["avoid_s"] = np.where(c["cand"] & (c["edge"] < 0), -c["p"] * c["edge"], -np.inf)
    c["look"] = (c.groupby(KEY)["look_s"].rank(ascending=False, method="first") <= 2) & np.isfinite(c["look_s"])
    c["avoid"] = (c.groupby(KEY)["avoid_s"].rank(ascending=False, method="first") <= 2) & np.isfinite(c["avoid_s"])
    c["cat"] = np.where(c["look"], "look", np.where(c["avoid"], "avoid", "other"))
    return c.merge(ag, on=KEY + ["pitch_type"], how="left").fillna({"dec": 0, "xw": 0, "npit": 0, "dmg_sum": 0})


print("\n[1] 공격 모드 — 앱이 고른 '노릴 공' vs '참을 공'의 실제 스윙당 가치 (비-2스트라이크, 결과가 난 스윙 기준)")
res_off = {}
for personal, label in ((True, "개인화(앱)"), (False, "리그 평균만")):
    c = pick_offense(personal); res_off[label] = c
    l0, a0, se = boot_gap(c, "batter", "xw", "dec", "look", "avoid")
    nl = int(c.loc[c.cat == "look", "dec"].sum()); na = int(c.loc[c.cat == "avoid", "dec"].sum())
    print(f"  {label:<10} 노릴 공 {l0:.3f} (결과 스윙 {nl:,}) · 참을 공 {a0:.3f} (결과 스윙 {na:,}) · 차이 {l0-a0:+.3f} ± {se:.3f}")

c = res_off["개인화(앱)"]
print("\n  구종별 (개인화) — 같은 구종 안에서도 '노릴 공으로 뽑힌 경우'가 '참을 공으로 뽑힌 경우'보다 실제로 좋은가")
print("  구종   노릴 공(스윙수)       참을 공(스윙수)       차이 ± 1σ        해석")
for t, s in sorted(c.groupby("pitch_type"), key=lambda kv: -kv[1]["dec"].sum()):
    nl = s.loc[s.cat == "look", "dec"].sum(); na = s.loc[s.cat == "avoid", "dec"].sum()
    if nl < MIN_TYPE_SWINGS or na < MIN_TYPE_SWINGS:
        continue
    l0, a0, se = boot_gap(s, "batter", "xw", "dec", "look", "avoid")
    verdict = "맞음" if (l0 - a0) > 1.5 * se else ("방향만 맞음" if l0 > a0 else "맞지 않음")
    print(f"  {t:<5} {l0:6.3f} ({int(nl):>6,})    {a0:6.3f} ({int(na):>6,})    {l0-a0:+.3f} ± {se:.3f}   {verdict}")

# =====================================================================
# [2] 수비 모드 — 던질 공 / 피할 공
# =====================================================================
def pick_defense(personal):
    c = with_values(ctx, personal)
    grp = [c[k] for k in KEY]
    vbar = (c["p"] * c["dmg"]).groupby(grp).transform("sum")
    c["edge"] = c["dmg"] - vbar
    c["cand"] = c["p"] >= MIN_USAGE_FOR_PICK
    c["thr_s"] = np.where(c["cand"], c["dmg"], np.inf)
    c["avd_s"] = np.where(c["cand"], c["dmg"], -np.inf)
    c["throw"] = (c.groupby(KEY)["thr_s"].rank(ascending=True, method="first") <= 3) & np.isfinite(c["thr_s"])
    c["avoid"] = (c.groupby(KEY)["avd_s"].rank(ascending=False, method="first") <= 1) & np.isfinite(c["avd_s"])
    c["cat"] = np.where(c["avoid"], "avoid", np.where(c["throw"], "throw", "other"))   # 후보가 4개 이하이면 겹칠 수 있어 '피할 공'을 우선
    return c.merge(ag, on=KEY + ["pitch_type"], how="left").fillna({"dec": 0, "xw": 0, "npit": 0, "dmg_sum": 0})


print("\n[2] 수비 모드 — 앱이 고른 '던질 공'(기대 피해 낮은 3개) vs '피할 공'(가장 높은 1개)의 실제 투구당 기대 피해 (낮을수록 투수 유리)")
res_def = {}
for personal, label in ((True, "개인화(앱)"), (False, "리그 평균만")):
    c = pick_defense(personal); res_def[label] = c
    t0, a0, se = boot_gap(c, "pitcher", "dmg_sum", "npit", "throw", "avoid")
    nt = int(c.loc[c.cat == "throw", "npit"].sum()); na = int(c.loc[c.cat == "avoid", "npit"].sum())
    print(f"  {label:<10} 던질 공 {t0:.4f} (투구 {nt:,}) · 피할 공 {a0:.4f} (투구 {na:,}) · 차이 {t0-a0:+.4f} ± {se:.4f}  (음수여야 앱 순위가 맞음)")

c = res_def["개인화(앱)"]
print("\n  구종별 (개인화)")
print("  구종   던질 공(투구수)        피할 공(투구수)        차이 ± 1σ          해석")
for t, s in sorted(c.groupby("pitch_type"), key=lambda kv: -kv[1]["npit"].sum()):
    nt = s.loc[s.cat == "throw", "npit"].sum(); na = s.loc[s.cat == "avoid", "npit"].sum()
    if nt < MIN_TYPE_PITCHES or na < MIN_TYPE_PITCHES:
        continue
    t0, a0, se = boot_gap(s, "pitcher", "dmg_sum", "npit", "throw", "avoid")
    verdict = "맞음" if (a0 - t0) > 1.5 * se else ("방향만 맞음" if t0 < a0 else "맞지 않음")
    print(f"  {t:<5} {t0:7.4f} ({int(nt):>7,})   {a0:7.4f} ({int(na):>7,})   {t0-a0:+.4f} ± {se:.4f}   {verdict}")

# =====================================================================
# [3] 지수 보정 — 구종별: 앱 지수 구간 vs 실제 지수
# =====================================================================
print("\n[3] 공격 지수 보정 (구종별) — 지수 = 구종 스윙당 가치 ÷ 그 문맥 가중 평균 ×100.  기울기 = (실제 지수−100)/(예측 지수−100), 1이면 정확")
cc = res_off["개인화(앱)"]
cc = cc[cc["cand"] & cc["ratio"].notna()].copy()
ctx_tot = ag.groupby(KEY)[["dec", "xw"]].sum().rename(columns={"dec": "td", "xw": "tx"}).reset_index()
cc = cc.merge(ctx_tot, on=KEY, how="left")
cc["bin"] = pd.cut(cc["ratio"], [0, 0.8, 0.9, 1.0, 1.1, 1.25, 10])
print("  구종   구간(예측 비율)    예측지수  실제지수  결과스윙수")
for t, s in sorted(cc.groupby("pitch_type"), key=lambda kv: -kv[1]["dec"].sum()):
    if s["dec"].sum() < 3 * MIN_TYPE_SWINGS:
        continue
    pts = []
    for b, g in s.groupby("bin", observed=True):
        sd = g["dec"].sum()
        if sd < 100 or g["td"].sum() == 0:
            continue
        ref = g["tx"].sum() / g["td"].sum()
        if ref <= 0:
            continue
        pi = g["ratio"].mean() * 100; ai = (g["xw"].sum() / sd) / ref * 100
        pts.append((pi, ai, sd)); print(f"  {t:<5} {str(b):<16} {pi:7.0f}  {ai:7.0f}  {int(sd):>9,}")
    if len(pts) >= 3:
        x = np.array([p[0] - 100 for p in pts]); y = np.array([p[1] - 100 for p in pts]); w = np.array([p[2] for p in pts], float)
        if (w * x * x).sum() > 0:
            print(f"  {t:<5} → 기울기 {(w * x * y).sum() / (w * x * x).sum():.2f}")
print("\n끝. (개인화가 리그 평균만 쓴 경우보다 차이가 크고 구종 대부분에서 '맞음'이면 앱 순위가 구종 단위에서도 유효합니다.)")
