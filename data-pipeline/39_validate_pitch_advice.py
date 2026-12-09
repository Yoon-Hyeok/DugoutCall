"""
노릴 공 / 참을 공 (src/pitchAdvice.js) 지수의 예측력 검증 — 시간 분할 백테스트
------------------------------------------------------------
과거 구간(P1+P2, 앞 75%)으로 앱과 같은 방식으로 표를 만들고, 마지막 구간(P3, 뒤 25%)의 실제 투구로 맞는지 봅니다.

[A] 예상 구종 비율: 투수 카운트별 비율(수축 SHRINK_MIX=60)이 실제 던진 구종을 얼마나 잘 맞추는가
    - 로그손실을 비교: 리그 카운트 평균 / 투수 레퍼토리×카운트 쏠림(사전분포) / 앱 방식 / 수축 강도 격자
[B] 구종 지표(스윙·헛스윙·인플레이·삼진·피해): 리그(카운트×구종) 기준에 타자·투수 비율을 곱한 예측이
    리그 기준만 쓴 예측보다 실제를 더 잘 맞추는가 (MSE 개선, 편차 기울기 — 1에 가까우면 수축이 적절)
[C] 노릴 공 / 참을 공 순위: 앱 방식으로 look/avoid 를 고르고, 실제 그 구종에서 나온 '스윙당 가치'가
    look > avoid 인지, 개인화(타자·투수)가 리그 평균 순위보다 나은지 (타자 단위 부트스트랩 오차)
[D] 코스(존) 순위의 근거인 타자 존별 xwOBA: 타자 전체 평균과 절반씩 섞는 방식(앱)이 적절한지

실행:  python 39_validate_pitch_advice.py      (statcast_raw_*.parquet 필요, 인터넷 불필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags

# ---- 앱(src/pitchAdvice.js)과 같은 상수
SHRINK_MIX = 60
SHRINK_METRIC = {"dmg": 250, "whiff": 120, "gb": 150, "air": 150, "k": 600, "bip": 150, "swing": 120}
MIN_USAGE_FOR_PICK = 0.03
MIN_ZONE_N = 20
TWO_STRIKE = {"two_strike", "full"}
MET = ["swing", "whiff", "bip", "gb", "air", "k", "dmg"]
FLAG = {"swing": "swing", "whiff": "whiff", "bip": "bip", "gb": "gb", "air": "air", "k": "k_end", "dmg": "xw_bip"}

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


# =====================================================================
# [A] 예상 구종 비율
# =====================================================================
print("\n[A] 예상 구종 비율 — 실제 던진 구종에 준 확률의 평균 로그손실(낮을수록 좋음), 검증 투구 기준")
ars = past.groupby(["pitcher", "pitch_type"])["w"].sum().reset_index(name="n")           # 레퍼토리(카운트 무관)
lgA = past.groupby("pitch_type")["w"].sum(); lgA = lgA / lgA.sum()
lgB = past.groupby(["bucket", "pitch_type"])["w"].sum().reset_index(name="n")
lgB["s"] = lgB["n"] / lgB.groupby("bucket")["n"].transform("sum")
cell = past.groupby(["pitcher", "stand", "bucket", "pitch_type"])["w"].sum().reset_index(name="n")
types = sorted(past["pitch_type"].unique())
T = {t: i for i, t in enumerate(types)}
nT = len(types)

lgB_m = np.zeros((7, nT)); bidx = {}
from pitch_utils import BUCKETS
for bi, b in enumerate(BUCKETS):
    bidx[b] = bi
for r in lgB.itertuples():
    lgB_m[bidx[r.bucket], T[r.pitch_type]] = r.s
lgA_v = np.array([lgA.get(t, 0.0) for t in types])
tilt = np.divide(lgB_m, lgA_v[None, :], out=np.ones_like(lgB_m), where=lgA_v[None, :] > 0)

ars_d = {}
for r in ars.itertuples():
    ars_d.setdefault(r.pitcher, np.zeros(nT))[T[r.pitch_type]] = r.n
cell_d = {}
for r in cell.itertuples():
    cell_d.setdefault((r.pitcher, r.stand, r.bucket), np.zeros(nT))[T[r.pitch_type]] = r.n

tc = test.groupby(["pitcher", "stand", "bucket", "pitch_type"]).size().reset_index(name="c")
tc = tc[tc["pitch_type"].isin(T)]
groups = {}
for r in tc.itertuples():
    groups.setdefault((r.pitcher, r.stand, r.bucket), np.zeros(nT))[T[r.pitch_type]] = r.c

Ks = [0, 15, 30, 60, 120, 240, 1e9]
ll = {"league": 0.0, "arsenal×tilt(K=∞)": 0.0}
llK = {k: 0.0 for k in Ks}
N = 0; unseen = 0; nopitch = 0; EPS = 1e-4
for (p, st, b), cnt in groups.items():
    tot = cnt.sum()
    a = ars_d.get(p)
    if a is None or a.sum() == 0:
        nopitch += tot            # 과거 기록이 없는 투수(신인 등) — 앱도 추천 불가
        continue
    N += tot
    league = lgB_m[bidx[b]]
    ll["league"] += (cnt * np.log(np.maximum(league, EPS))).sum()
    prior = a / a.sum() * tilt[bidx[b]]
    prior = prior / prior.sum() if prior.sum() > 0 else league
    cl = cell_d.get((p, st, b), np.zeros(nT)); n = cl.sum()
    ll["arsenal×tilt(K=∞)"] += (cnt * np.log(np.maximum(prior, EPS))).sum()
    unseen += cnt[(prior == 0)].sum()
    for K in Ks:
        if K >= 1e9 or n == 0:
            m = prior
        else:
            m = (cl + K * prior) / (n + K) if K > 0 else cl / n
        llK[K] += (cnt * np.log(np.maximum(m, EPS))).sum()
print(f"  평가 투구 {int(N):,}  (과거 기록 없는 투수 투구 {int(nopitch):,} 제외, 레퍼토리에 없던 구종 {unseen/N:.2%})")
print(f"  리그 카운트 평균만            {-ll['league']/N:.4f}")
print(f"  레퍼토리×카운트 쏠림(셀 무시)  {-ll['arsenal×tilt(K=∞)']/N:.4f}")
for K in Ks:
    if K >= 1e9: continue
    tag = "  ← 앱" if K == SHRINK_MIX else ""
    print(f"  셀 수축 K={int(K):>3}                 {-llK[K]/N:.4f}{tag}")
best = min((k for k in Ks if k < 1e9), key=lambda k: -llK[k])
print(f"  → 로그손실 최소 K = {int(best)} (앱 {SHRINK_MIX}); 앱과 최소의 차이 {(-llK[SHRINK_MIX]+llK[best])/N*1000:.2f}‰ (작을수록 앱 설정이 적절)")


# =====================================================================
# [B] 구종 지표 예측: 리그(카운트×구종) × 타자 비율 × 투수 비율
# =====================================================================
print("\n[B] 구종 지표 예측력 — 검증 투구 1개당 실제값 대비")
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
        e = j[m].to_numpy()
        e = np.where(np.isnan(e), 0, e)
        r = (n * e + k_map[m] * la) / (n + k_map[m])
        t[f"{tag}_{m}"] = np.where(la > 0, r / np.where(la > 0, la, 1), 1.0)
    t[f"{tag}_n"] = n
    return t

T0 = test[test["pitch_type"].isin(lgAll.index)].copy()
idx = pd.MultiIndex.from_frame(T0[["bucket", "pitch_type"]])
for m in MET:
    base = lgBk[m].reindex(idx).to_numpy()
    T0[f"lg_{m}"] = np.where(np.isnan(base), T0["pitch_type"].map(lgAll[m]).to_numpy(), base)
T0 = attach(T0, bat, ["batter", "pitch_type"], "rb", SHRINK_METRIC)
T0 = attach(T0, pit, ["pitcher", "pitch_type"], "rp", SHRINK_METRIC)
w = T0["w"].to_numpy()

print("  지표        리그만 MSE   +타자     +투수     +둘다(앱)   앱 MSE 개선   편차 기울기(타자·투수 곱 효과, 1=적절)")
for m in MET:
    y = T0[FLAG[m]].to_numpy()
    lg = T0[f"lg_{m}"].to_numpy()
    rb = T0[f"rb_{m}"].to_numpy(); rp = T0[f"rp_{m}"].to_numpy()
    def mse(p): return np.average((y - p) ** 2, weights=w)
    m0, mb, mp, mboth = mse(lg), mse(lg * rb), mse(lg * rp), mse(lg * rb * rp)
    dev_p = lg * rb * rp - lg; dev_y = y - lg
    slope = np.average(dev_p * dev_y, weights=w) / np.average(dev_p ** 2, weights=w)
    print(f"  {m:<8} {m0:11.5f} {mb:9.5f} {mp:9.5f} {mboth:10.5f}   {(m0-mboth)/m0:9.2%}   {slope:6.2f}")

print("\n  지표별 수축 강도(투구 수) 격자 — 타자·투수에 같은 K 를 쓸 때 MSE (낮을수록 좋음), 앱 값 표시")
for m in ["dmg", "whiff", "swing", "k"]:
    y = T0[FLAG[m]].to_numpy(); lg = T0[f"lg_{m}"].to_numpy()
    out = []
    for mult in (0.25, 0.5, 1, 2, 4, 8):
        km = dict(SHRINK_METRIC); km[m] = SHRINK_METRIC[m] * mult
        tt = T0[["pitch_type", "batter", "pitcher"]].copy()
        tt = attach(tt, bat, ["batter", "pitch_type"], "rb", km); tt = attach(tt, pit, ["pitcher", "pitch_type"], "rp", km)
        p = lg * tt[f"rb_{m}"].to_numpy() * tt[f"rp_{m}"].to_numpy()
        out.append((SHRINK_METRIC[m] * mult, np.average((y - p) ** 2, weights=w)))
    s = "  ".join(f"K={int(k):>4}:{v:.5f}{'*' if abs(k-SHRINK_METRIC[m])<1e-9 else ''}" for k, v in out)
    print(f"  {m:<6} {s}")


# =====================================================================
# [C] 노릴 공 / 참을 공 순위 (공격 모드, 상황 보정 제외: 주자·아웃 가치는 순위에 작게 영향)
# =====================================================================
print("\n[C] 노릴 공/참을 공 — 앱 방식으로 고른 구종의 '실제' 스윙당 가치 (결과가 난 스윙 기준: 헛스윙=0, 인플레이=기대 wOBA)")
ctx = test.groupby(["batter", "pitcher", "stand", "bucket"]).size().reset_index(name="cn")
art = ars.rename(columns={"n": "an"})
ctx = ctx.merge(art[["pitcher", "pitch_type", "an"]], on="pitcher")
ctx["bidx"] = ctx["bucket"].map(bidx)
ctx["ti"] = ctx["pitch_type"].map(T)
ctx = ctx.dropna(subset=["ti"]).copy(); ctx["ti"] = ctx["ti"].astype(int)
atot = ctx.groupby(["batter", "pitcher", "stand", "bucket"])["an"].transform("sum")
ctx["tiltv"] = tilt[ctx["bidx"].to_numpy(), ctx["ti"].to_numpy()]
ctx["pr"] = ctx["an"] / atot * ctx["tiltv"]
ctx["pr"] = ctx["pr"] / ctx.groupby(["batter", "pitcher", "stand", "bucket"])["pr"].transform("sum")
cl = cell.rename(columns={"n": "cn_"})
ctx = ctx.merge(cl[["pitcher", "stand", "bucket", "pitch_type", "cn_"]], on=["pitcher", "stand", "bucket", "pitch_type"], how="left")
ctx["cn_"] = ctx["cn_"].fillna(0)
ctx["celln"] = ctx.groupby(["batter", "pitcher", "stand", "bucket"])["cn_"].transform("sum")
ctx["p"] = (ctx["cn_"] + SHRINK_MIX * ctx["pr"]) / (ctx["celln"] + SHRINK_MIX)
ctx["p"] = ctx["p"] / ctx.groupby(["batter", "pitcher", "stand", "bucket"])["p"].transform("sum")

def with_values(c, personal):
    c = c.copy()
    idxc = pd.MultiIndex.from_frame(c[["bucket", "pitch_type"]])
    lgv = {}
    for m in MET:
        base = lgBk[m].reindex(idxc).to_numpy()
        lgv[m] = np.where(np.isnan(base), c["pitch_type"].map(lgAll[m]).to_numpy(), base)
    tmp = c[["pitch_type", "batter", "pitcher"]].copy()
    if personal:
        tmp = attach(tmp, bat, ["batter", "pitch_type"], "rb", SHRINK_METRIC); tmp = attach(tmp, pit, ["pitcher", "pitch_type"], "rp", SHRINK_METRIC)
    mm = {m: lgv[m] * (tmp[f"rb_{m}"].to_numpy() * tmp[f"rp_{m}"].to_numpy() if personal else 1.0) for m in MET}
    dec = mm["whiff"] + mm["bip"]
    swv = mm["dmg"] / np.maximum(dec, 0.03)
    c["swv"] = swv; c["pdec"] = dec
    c["swing_w"] = mm["swing"]
    return c

# 스윙당 가치는 앱처럼 2스트라이크 계열에선 파울 가치를 넣어야 하나, 여기선 '결과가 난 스윙' 기준으로만 비교하므로 비-2스트라이크 구간만 사용
ctx = ctx[~ctx["bucket"].isin(TWO_STRIKE)].copy()
actual = test[~test["bucket"].isin(TWO_STRIKE)].copy()
actual["dec_a"] = (actual["whiff"] + actual["bip"]).astype(float)
actual["xw_dec"] = np.where(actual["dec_a"] > 0, actual["xw_bip"], 0.0)
ag = actual.groupby(["batter", "pitcher", "stand", "bucket", "pitch_type"]).agg(dec=("dec_a", "sum"), xw=("xw_dec", "sum"), np_=("w", "size")).reset_index()

def pick(personal):
    c = with_values(ctx, personal)
    key = ["batter", "pitcher", "stand", "bucket"]
    c["wt"] = c["p"] * c["pdec"]
    vbar = (c["wt"] * c["swv"]).groupby([c[k] for k in key]).transform("sum") / c["wt"].groupby([c[k] for k in key]).transform("sum").replace(0, np.nan)
    c["edge"] = c["swv"] - vbar
    c["cand"] = c["p"] >= MIN_USAGE_FOR_PICK
    c["look_s"] = np.where(c["cand"] & (c["edge"] > 0), c["p"] * c["edge"], -np.inf)
    c["avoid_s"] = np.where(c["cand"] & (c["edge"] < 0), -c["p"] * c["edge"], -np.inf)
    c["look"] = c.groupby(key)["look_s"].rank(ascending=False, method="first") <= 2
    c["look"] &= np.isfinite(c["look_s"])
    c["avoid"] = c.groupby(key)["avoid_s"].rank(ascending=False, method="first") <= 2
    c["avoid"] &= np.isfinite(c["avoid_s"])
    c["cat"] = np.where(c["look"], "look", np.where(c["avoid"], "avoid", "other"))
    return c.merge(ag, on=key + ["pitch_type"], how="left").fillna({"dec": 0, "xw": 0})

def boot(c, B=200):
    c = c.fillna({"dec": 0, "xw": 0})
    g = c.groupby(["batter", "cat"])[["dec", "xw", "np_"]].sum().reset_index()
    bs = g["batter"].unique()
    piv = {cat: g[g["cat"] == cat].set_index("batter") for cat in ("look", "avoid")}
    def gap(ids):
        r = {}
        for cat in ("look", "avoid"):
            s = piv[cat].reindex(ids).fillna(0)
            r[cat] = s["xw"].sum() / max(s["dec"].sum(), 1)
        return r["look"], r["avoid"]
    l0, a0 = gap(bs)
    gs = []
    for _ in range(B):
        ids = rng.choice(bs, size=len(bs), replace=True)
        # reindex 는 중복 ID 를 허용
        l, a = gap(ids); gs.append(l - a)
    return l0, a0, np.std(gs)

res = {}
for personal, label in ((True, "개인화(앱: 타자·투수 반영)"), (False, "리그 평균만(구종×카운트)")):
    c = pick(personal)
    res[label] = c
    l0, a0, se = boot(c)
    nl = int(c.loc[c["cat"] == "look", "dec"].sum()); na = int(c.loc[c["cat"] == "avoid", "dec"].sum())
    pe = c[c["cat"] != "other"]
    print(f"  {label}")
    print(f"     노릴 공 실제 스윙당 가치 {l0:.3f} (결과 스윙 {nl:,}) · 참을 공 {a0:.3f} (결과 스윙 {na:,}) · 차이 {l0-a0:+.3f} ± {se:.3f}(타자 부트스트랩 1σ)")

# 개인화 vs 리그만: 둘의 look 구종이 다른 문맥만 비교 (개인화가 실제로 판단을 바꾼 경우)
cp, cg = res["개인화(앱: 타자·투수 반영)"], res["리그 평균만(구종×카운트)"]
key = ["batter", "pitcher", "stand", "bucket", "pitch_type"]
m = cp[key + ["cat", "dec", "xw"]].merge(cg[key + ["cat"]], on=key, suffixes=("_p", "_g"))
chg = m[(m["cat_p"] != m["cat_g"])]
for a, b in (("look", "other"), ("other", "look"), ("avoid", "other"), ("other", "avoid"), ("look", "avoid"), ("avoid", "look")):
    s = chg[(chg["cat_p"] == a) & (chg["cat_g"] == b)]
    if s["dec"].sum() >= 200:
        print(f"     개인화={a} / 리그만={b}: 실제 스윙당 가치 {s['xw'].sum()/s['dec'].sum():.3f} (결과 스윙 {int(s['dec'].sum()):,})")

# 앱이 보여주는 '지수'(구종 스윙당 가치 / 평균×100) 구간별 실제
c = cp.copy()
k4 = [c[k] for k in ["batter", "pitcher", "stand", "bucket"]]
c["wt"] = c["p"] * c["pdec"]
vb = (c["wt"] * c["swv"]).groupby(k4).transform("sum") / c["wt"].groupby(k4).transform("sum").replace(0, np.nan)
c["ratio"] = c["swv"] / vb
c = c[c["cand"] & c["ratio"].notna()]
print("\n  앱 지수(구종 가치 ÷ 그 문맥 평균 ×100) 구간별 — 예측 지수 평균 vs 실제 지수 (실제 = 구간 스윙당 가치 ÷ 같은 문맥 평균)")
c["bin"] = pd.cut(c["ratio"], [0, 0.8, 0.9, 1.0, 1.1, 1.25, 10])
# 같은 문맥 실제 평균(검증 구간 결과 스윙 가중)
key4 = ["batter", "pitcher", "stand", "bucket"]
ctx_tot = ag.groupby(key4)[["dec", "xw"]].sum().rename(columns={"dec": "td", "xw": "tx"}).reset_index()
c = c.merge(ctx_tot, on=key4, how="left")
rows = []
for b, s in c.groupby("bin", observed=True):
    sd = s["dec"].sum()
    if sd < 300: continue
    act = s["xw"].sum() / sd
    ref = s["tx"].sum() / s["td"].sum() if s["td"].sum() else np.nan
    rows.append((str(b), s["ratio"].mean() * 100, act / ref * 100 if ref else np.nan, int(sd)))
print("    구간(비율)         예측지수   실제지수   결과스윙수")
for r in rows:
    print(f"    {r[0]:<16} {r[1]:7.0f}   {r[2]:7.0f}   {r[3]:>9,}")


# =====================================================================
# [D] 타자 존별 타구 질
# =====================================================================
print("\n[D] 타자 존별 xwOBA — 검증 구간 인플레이 타구의 실제 기대 wOBA 예측 (스트라이크존 1~9)")
pz = past[(past["bip"] == 1) & past["zone"].between(1, 9)]
tz = test[(test["bip"] == 1) & test["zone"].between(1, 9)].copy()
tz["zone"] = tz["zone"].astype(int)
pzz = past[past["zone"].between(1, 9)].copy(); pzz["zone"] = pzz["zone"].astype(int)
cnt_pitches = pzz.groupby(["batter", "zone"])["w"].sum().rename("zp")
bzx = pz.assign(zone=pz["zone"].astype(int)).groupby(["batter", "zone"]).apply(lambda g: np.average(g["xw_bip"], weights=g["w"]), include_groups=False).rename("zx")
bz = pd.concat([cnt_pitches, bzx], axis=1).reset_index()
bz = bz[(bz["zp"] >= MIN_ZONE_N) & bz["zx"].notna()]
bo = pz.groupby("batter").apply(lambda g: np.average(g["xw_bip"], weights=g["w"]), include_groups=False).rename("bo").reset_index()
lgz = pz.assign(zone=pz["zone"].astype(int)).groupby("zone").apply(lambda g: np.average(g["xw_bip"], weights=g["w"]), include_groups=False).rename("lz").reset_index()
tz = tz.merge(bo, on="batter", how="inner").merge(lgz, on="zone", how="left").merge(bz[["batter", "zone", "zx"]], on=["batter", "zone"], how="left")
tz = tz[tz["zx"].notna()]
y = tz["xw_bip"].to_numpy(); wz = tz["w"].to_numpy()
print(f"  검증 인플레이 {len(tz):,} (타자 존 표본 충분한 경우만)")
print("  예측 방식                           MSE")
lg_mean = np.average(y, weights=wz)
print(f"  전체 평균                          {np.average((y-lg_mean)**2, weights=wz):.5f}")
print(f"  타자 전체 xwOBA만                  {np.average((y-tz['bo'])**2, weights=wz):.5f}")
print(f"  리그 존 평균만                     {np.average((y-tz['lz'])**2, weights=wz):.5f}")
for a in (0.25, 0.5, 0.75, 1.0):
    p = a * tz["zx"] + (1 - a) * tz["bo"]
    tag = "  ← 앱(0.5)" if a == 0.5 else ""
    print(f"  타자 존×{a:.2f} + 타자전체×{1-a:.2f}      {np.average((y-p)**2, weights=wz):.5f}{tag}")
# 존 효과(리그 존 평균 대비 타자 편차)가 실제 편차를 예측하는지
dev_pred = (tz["zx"] - tz["bo"]); dev_act = (y - tz["bo"])
sl = np.average(dev_pred * dev_act, weights=wz) / np.average(dev_pred ** 2, weights=wz)
print(f"  타자 존 편차(존xw−전체xw) → 실제 편차 기울기 {sl:.2f}  (앱은 0.5 로 당김. 0.5 근처면 적절, 훨씬 작으면 존 정보가 거의 노이즈)")
