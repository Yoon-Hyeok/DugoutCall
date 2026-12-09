"""
검증 실험: 투수는 '이 타자가 약한 구종' 쪽으로 구종 선택을 기울이는가? (β 추정)
------------------------------------------------------------
앱의 "예상 구종"은 투수 자신의 카운트별 비율(기준)을 쓰고, 타자 약점 쪽 기울기(β)는 아직 넣지 않았습니다.
이 스크립트는 β가 실제로 0보다 큰지, 넣으면 예측이 좋아지는지를 데이터로 확인합니다.

방법 (누수 방지)
  - 학습 구간: 마지막 시즌을 제외한 모든 시즌. 마지막 시즌은 검증(holdout) 전용.
  - 기준 확률 q_k : 투수×타자손×카운트구간의 구종 비율을 투수×타자손 전체 비율 쪽으로 60구분 수축.
  - 타자 약점 L(b,k) = ln( 타자 b의 구종 k 투구당 기대 피해 / 리그 구종 k 평균 ), 50구분 수축 (학습 구간만 사용).
  - 기울인 확률 ∝ q_k · exp(-β · L(b,k))   (β>0 이면 타자가 잘 치는 구종은 덜, 약한 구종은 더 던진다)
  - β 격자(−1~+3)에서 holdout 로그손실을 비교. β=0(기준) 대비 개선량과 최적 β를 출력.
해석
  - 최적 β가 0에 가깝거나 개선이 거의 없으면 → 앱에 기울기를 넣지 않는 것이 맞음(현재 상태 유지).
  - 최적 β가 뚜렷하게 양수이고 개선이 있으면 → pitchAdvice.js 의 predictMix 에 같은 기울기를 넣을 근거가 됨.

    python 27_validate_tilt.py
"""
import numpy as np
from season_weighting import load_combined_statcast
from pitch_utils import add_pitch_flags

K_MIX = 60.0
K_BAT = 50.0
MIN_SHARE = 0.02
BETAS = np.round(np.arange(-1.0, 3.01, 0.25), 2)

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = add_pitch_flags(df)
d = d[d["stand"].isin(["L", "R"])]
last = d["season"].max()
tr, ho = d[d["season"] < last].copy(), d[d["season"] == last].copy()
if tr.empty or ho.empty:
    raise SystemExit("학습/검증을 나눌 시즌이 부족합니다 (최소 2개 시즌 필요).")
print(f"학습 {sorted(tr['season'].unique())} / 검증 {last}  (검증 투구 {len(ho):,})")

# ---- 타자 약점 L(b,k)
tr["xw"] = tr["xw_bip"] * tr["w"]
lg = tr.groupby("pitch_type").agg(x=("xw", "sum"), n=("w", "sum"))
lg_rate = (lg["x"] / lg["n"]).to_dict()
bk = tr.groupby(["batter", "pitch_type"]).agg(x=("xw", "sum"), n=("w", "sum")).reset_index()
bk["lr"] = [np.log(((x + K_BAT * lg_rate[t]) / (n + K_BAT)) / lg_rate[t]) if lg_rate.get(t, 0) > 0 else 0.0
            for x, n, t in zip(bk["x"], bk["n"], bk["pitch_type"])]
L = {(b, t): v for b, t, v in zip(bk["batter"], bk["pitch_type"], bk["lr"])}

# ---- 투수 기준 비율 q
all_ = tr.groupby(["pitcher", "stand", "pitch_type"])["w"].sum().reset_index(name="n")
all_["share"] = all_["n"] / all_.groupby(["pitcher", "stand"])["n"].transform("sum")
cell = tr.groupby(["pitcher", "stand", "bucket", "pitch_type"])["w"].sum().reset_index(name="n")
cell_tot = cell.groupby(["pitcher", "stand", "bucket"])["n"].sum().to_dict()
cell_n = {(p, s, b, t): n for p, s, b, t, n in zip(cell["pitcher"], cell["stand"], cell["bucket"], cell["pitch_type"], cell["n"])}
arsenal = {}
for (p, s), g in all_[all_["share"] >= MIN_SHARE].groupby(["pitcher", "stand"]):
    arsenal[(p, s)] = dict(zip(g["pitch_type"], g["share"]))

tot_ll = np.zeros(len(BETAS)); n_used = 0; n_all = len(ho)
by_bucket = {}
for (p, s, b), g in ho.groupby(["pitcher", "stand", "bucket"]):
    ars = arsenal.get((p, s))
    if not ars:
        continue
    types = list(ars.keys())
    tot = cell_tot.get((p, s, b), 0.0)
    q = np.array([(cell_n.get((p, s, b, t), 0.0) + K_MIX * ars[t]) / (tot + K_MIX) for t in types])
    q = q / q.sum()
    idx = {t: i for i, t in enumerate(types)}
    keep = g["pitch_type"].isin(idx)
    g = g[keep]
    if g.empty:
        continue
    y = g["pitch_type"].map(idx).to_numpy()
    Lm = np.array([[L.get((bt, t), 0.0) for t in types] for bt in g["batter"]])   # (rows, K)
    logq = np.log(q)[None, :]
    ll = np.empty(len(BETAS))
    for j, beta in enumerate(BETAS):
        z = logq - beta * Lm
        z = z - z.max(axis=1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        ll[j] = lp[np.arange(len(y)), y].sum()
    tot_ll += ll; n_used += len(y)
    a = by_bucket.setdefault(b, [np.zeros(len(BETAS)), 0]); a[0] += ll; a[1] += len(y)

if n_used == 0:
    raise SystemExit("평가할 투구가 없습니다.")
loss = -tot_ll / n_used
base = loss[list(BETAS).index(0.0)]
best = int(np.argmin(loss))
print(f"\n평가 투구 {n_used:,} / {n_all:,} (레퍼토리 밖 구종·표본 없는 투수 제외)")
print("β      로그손실   기준 대비")
for b_, l_ in zip(BETAS, loss):
    print(f"{b_:5.2f}  {l_:.5f}   {l_ - base:+.5f}")
print(f"\n최적 β = {BETAS[best]}  (기준 β=0 대비 {loss[best] - base:+.5f}, 상대 {100 * (loss[best] - base) / base:+.3f}%)")
print("\n카운트 구간별 최적 β")
for b, (ll, n) in by_bucket.items():
    lo = -ll / n
    print(f"  {b:<11} n={n:>8,}  β*={BETAS[int(np.argmin(lo))]:5.2f}  개선 {lo[int(np.argmin(lo))] - lo[list(BETAS).index(0.0)]:+.5f}")
print("\n판단 기준: 개선이 로그손실의 0.1% 미만이면 기울기를 넣을 근거가 약합니다.")
