"""
오늘 경기 구종 비율 보정(pitchAdvice.js predictMix 의 today 기울임) 검증 — 시간 분할 백테스트
------------------------------------------------------------
과거 구간(앞 75%)으로 평소 구종 비율(앱과 같은 방식, 수축 K=60)을 만들고, 마지막 25% 구간의 투구마다
"그 경기에서 그 투수가 이 투구 직전까지 던진 구종"으로 앱처럼 기울인 예측과 기울이지 않은 예측을 비교한다.
  기울임: 평소 레퍼토리 비율 a 를 TODAY_K 구만큼 깔고 오늘 투구를 더해 수축 → 비율 변화 배수를 0.5~2 로 제한해 곱하고 다시 정규화
지표는 실제 던진 구종에 준 확률의 평균 로그손실(낮을수록 좋음). 오늘 던진 구수(레퍼토리 구종 기준) 구간별로도 본다.

실행:  python 40_validate_today_mix.py      (statcast_raw_*.parquet 필요, 인터넷 불필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags, BUCKETS

SHRINK_MIX = 60
TODAY_K_APP = 10          # 앱 현재값(검증 결과 반영). 이전 값은 60
CAP = (0.0, 1e9)          # 앱 현재: 배수 상한 없음. 이전: (0.5, 2.0)
EPS = 1e-4

print("데이터 로드…")
df, pa = load_pa()
c1, c2 = period_cuts(pa)
d = add_pitch_flags(df)
d = d[d["stand"].isin(["L", "R"])].copy()
d["game_date"] = pd.to_datetime(d["game_date"])
d["pitcher"] = d["pitcher"].astype("int64")
past = d[d["game_date"] < c2]
test = d[d["game_date"] >= c2].copy()
types = sorted(past["pitch_type"].unique()); T = {t: i for i, t in enumerate(types)}; nT = len(types)
test = test[test["pitch_type"].isin(T)].copy()
print(f"과거 투구 {len(past):,} · 검증 투구 {len(test):,}")

# --- 평소 비율 재료 (39번과 동일)
bidx = {b: i for i, b in enumerate(BUCKETS)}
lgA = past.groupby("pitch_type")["w"].sum(); lgA = lgA / lgA.sum()
lgB = past.groupby(["bucket", "pitch_type"])["w"].sum().reset_index(name="n")
lgB["s"] = lgB["n"] / lgB.groupby("bucket")["n"].transform("sum")
lgB_m = np.zeros((7, nT))
for r in lgB.itertuples():
    lgB_m[bidx[r.bucket], T[r.pitch_type]] = r.s
lgA_v = np.array([lgA.get(t, 0.0) for t in types])
tilt = np.divide(lgB_m, lgA_v[None, :], out=np.ones_like(lgB_m), where=lgA_v[None, :] > 0)
ars = past.groupby(["pitcher", "pitch_type"])["w"].sum().reset_index(name="n")
ars_d = {}
for r in ars.itertuples():
    ars_d.setdefault(r.pitcher, np.zeros(nT))[T[r.pitch_type]] = r.n
cell = past.groupby(["pitcher", "stand", "bucket", "pitch_type"])["w"].sum().reset_index(name="n")
cell_d = {}
for r in cell.itertuples():
    cell_d.setdefault((r.pitcher, r.stand, r.bucket), np.zeros(nT))[T[r.pitch_type]] = r.n

test = test[test["pitcher"].isin(ars_d.keys())].copy()      # 과거 기록 없는 투수 제외
grp = test[["pitcher", "stand", "bucket"]].drop_duplicates().reset_index(drop=True)
base = np.zeros((len(grp), nT), dtype=np.float32)
A = np.zeros((len(grp), nT), dtype=np.float32)               # 레퍼토리 비율(카운트 무관)
for i, (p, st, b) in enumerate(zip(grp["pitcher"], grp["stand"], grp["bucket"])):
    a = ars_d[p]; a = a / a.sum(); A[i] = a
    prior = a * tilt[bidx[b]]; prior = prior / prior.sum() if prior.sum() > 0 else lgB_m[bidx[b]]
    cl = cell_d.get((p, st, b), np.zeros(nT)); n = cl.sum()
    m = (cl + SHRINK_MIX * prior) / (n + SHRINK_MIX)
    base[i] = m / m.sum()
test = test.merge(grp.reset_index().rename(columns={"index": "gid"}), on=["pitcher", "stand", "bucket"], how="left")
print(f"평가 투구 {len(test):,}")

# --- 오늘 경기 이 투구 직전까지 그 투수가 던진 구종 수 (정렬 순서: 경기·타석·투구번호)
test = test.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
oh = np.zeros((len(test), nT), dtype=np.float32)
ti = test["pitch_type"].map(T).to_numpy()
oh[np.arange(len(test)), ti] = 1
ohdf = pd.DataFrame(oh)
cum = ohdf.groupby([test["game_pk"].to_numpy(), test["pitcher"].to_numpy()]).cumsum().to_numpy() - oh   # 자기 자신 제외
gid = test["gid"].to_numpy()

Ks = [0, 3, 5, 7, 10, 15, 20, 30, 60]       # 0 = 기울임 없음
bins = [(0, 0), (1, 9), (10, 29), (30, 59), (60, 1e9)]
res = {K: np.zeros(len(test)) for K in Ks}
CAPS = [(0.5, 2.0), (0.33, 3.0), (0.25, 4.0), (0.0, 1e9)]
CAPK = (5, 10, 15, 20, 30)
resc = {(K, c): np.zeros(len(test)) for K in CAPK for c in CAPS}
CH = 100000
for s in range(0, len(test), CH):
    e = min(s + CH, len(test))
    b = base[gid[s:e]].astype(np.float64); a = A[gid[s:e]].astype(np.float64); t = cum[s:e].astype(np.float64)
    tn = (t * (a > 0)).sum(1, keepdims=True)
    y = ti[s:e]
    for K in Ks:
        if K == 0:
            m = b
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                f = ((t + K * a) / (tn + K)) / a
            f = np.where((a > 0) & (tn > 0), np.clip(f, CAP[0], CAP[1]), 1.0)
            m = b * f
            m = m / m.sum(1, keepdims=True)
        res[K][s:e] = -np.log(np.maximum(m[np.arange(e - s), y], EPS))
    for K in CAPK:
        with np.errstate(divide="ignore", invalid="ignore"):
            f0 = ((t + K * a) / (tn + K)) / a
        for c in CAPS:
            f = np.where((a > 0) & (tn > 0), np.clip(f0, c[0], c[1]), 1.0)
            m = b * f; m = m / m.sum(1, keepdims=True)
            resc[(K, c)][s:e] = -np.log(np.maximum(m[np.arange(e - s), y], EPS))
tn_all = (cum * (A[gid] > 0)).sum(1)

print("\n평균 로그손실 (낮을수록 좋음) — 오늘 이 투수가 던진 구수 구간별 · 기울임 없음 대비 차이(‰, 음수=개선)")
hdr = "  오늘 던진 구수      투구수   기울임없음 " + " ".join(f"K={K:>3}" for K in Ks[1:])
print(hdr)
for lo, hi in bins:
    msk = (tn_all >= lo) & (tn_all <= hi)
    if msk.sum() == 0: continue
    base_ll = res[0][msk].mean()
    row = " ".join(f"{(res[K][msk].mean() - base_ll) * 1000:+6.1f}" for K in Ks[1:])
    lab = f"{lo}" if lo == hi else (f"{lo}~{int(hi)}" if hi < 1e9 else f"{lo}+")
    print(f"  {lab:<14} {msk.sum():>10,}   {base_ll:8.4f}   {row}")
msk = np.ones(len(test), bool)
print(f"  {'전체':<14} {len(test):>10,}   {res[0].mean():8.4f}   " + " ".join(f"{(res[K].mean() - res[0].mean()) * 1000:+6.1f}" for K in Ks[1:]))
best = min(Ks[1:], key=lambda K: res[K].mean())
print(f"\n전체 기준 최소 K = {best} (앱 {TODAY_K_APP}). 앱 K 의 개선 {(res[TODAY_K_APP].mean()-res[0].mean())*1000:+.2f}‰, 최소 K 의 개선 {(res[best].mean()-res[0].mean())*1000:+.2f}‰")
print("\n상한(배수 제한) 비교 — 기울임 없음 대비 로그손실 차이(‰), K 별 / 이전 앱은 (0.5, 2), 현재 앱은 제한 없음")
for K in CAPK:
    print(f"  K={K}: " + "  ".join(f"{c}:{(resc[(K, c)].mean() - res[0].mean()) * 1000:+.1f}" for c in CAPS))
