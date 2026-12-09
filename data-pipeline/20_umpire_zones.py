"""
주심별 스트라이크존 경향
------------------------------------------------------------
주심이 "보통 심판보다" 얼마나 더 스트라이크를 잡는지를, 투구 위치·카운트가 같은 공들과 비교해서 계산합니다.

방법
  1) 판정이 나온 투구(콜 스트라이크 / 볼)만 사용. 스윙한 공은 심판 판정이 아니므로 제외.
  2) 리그 전체로 "이 위치·카운트·타석 방향의 공이 스트라이크로 불릴 확률"을 학습 (HistGradientBoosting).
     위치는 타자별 존 높이(sz_top/sz_bot)로 정규화.
  3) 주심별 (실제 스트라이크 − 기대 확률) 을 구함. 판정이 거의 확실한 공(기대 5% 미만/95% 초과)은
     심판 차이가 안 나므로 빼고, 경계선 공(기대 5~95%)만 평균.
     → cs_over: 경계선 콜 100개당 "평균 심판보다 더 잡아주는 스트라이크 수"
  4) 존 경계에서 가장 가까운 면(좌/우/위/아래) 기준으로 0.25ft 이내 공만 따로 모아 방향별 경향도 계산.
  5) 표본이 적으면 0 쪽으로 줄임(shrinkage): 값 × n/(n+K).
  6) 안정성 검증: 경기를 둘로 나눠 두 반쪽의 상관, 그리고 이른 시즌 vs 늦은 시즌의 상관을 출력.
     주심 효과가 실제로 지속되는 성질이 아니라면 앱에 쓰지 않는 게 맞습니다 (상관이 낮으면 알려줌).
     * 포수 프레이밍 효과가 섞여 있습니다(주심은 여러 포수와 만나서 대부분 상쇄되지만 완전하진 않음).

    python 20_umpire_zones.py
입력: statcast_raw_*.parquet, game_umpires.csv (19번)
산출물: umpire_zones.csv
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from season_weighting import load_combined_statcast

HALF_PLATE = 0.83          # 존 반폭(ft): 홈플레이트 8.5in + 공 반지름
EDGE_FT = 0.25             # 존 경계에서 이 거리 이내면 "경계" 공
SHRINK_K_ALL = 3000        # 전체 존 경향(cs_over) 수축: 경계선 콜 n 개일 때 n/(n+K) 만큼만 반영. 날짜 반분 검증(지속 기울기 β=0.39 @ n≈2200 → K≈3400, 평균 수준을 뺀 예측 MSE 최소 K=3000)
SHRINK_K_SIDE = 500        # 방향별(좌·우·위·아래) 수축: 평균 수준을 뺀 뒤 절반 예측 MSE 가 좌 K=600·우 300·아래 1000·위 300 에서 최소, 네 방향 합계는 K=300 62.7 · 600 61.9 · 1000 65.8 → 500 으로 설정. 이전 값은 300
SHRINK_K = SHRINK_K_ALL    # 아래 추가 검증 출력에서 '앱 수축 배수' 비교에 쓰는 기본값
MIN_BORDER = 150           # 이보다 적은 주심은 결과에서 제외
LOW_P, HIGH_P = 0.05, 0.95

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
import os
_UMP = "game_umpires.csv" if os.path.exists("game_umpires.csv") else os.path.join("..", "data", "game_umpires.csv")   # 19번 산출물: 이 폴더 또는 ../data
if not os.path.exists(_UMP):
    raise SystemExit("game_umpires.csv 가 없습니다. 19_game_umpires.py 를 먼저 실행하세요 (인터넷 필요, 이어받기 가능).")
ump = pd.read_csv(_UMP)
d = df[df["description"].isin(["called_strike", "ball", "blocked_ball"])].copy()
d = d.dropna(subset=["plate_x", "plate_z", "sz_top", "sz_bot", "balls", "strikes", "stand"])
d = d.merge(ump[["game_pk", "ump_id", "ump_name"]], on="game_pk", how="inner")
d = d[(d.sz_top - d.sz_bot) > 0.5]
d["strike"] = (d["description"] == "called_strike").astype(int)
d["zn"] = (d["plate_z"] - d["sz_bot"]) / (d["sz_top"] - d["sz_bot"])
d["stand_r"] = (d["stand"] == "R").astype(int)
print(f"판정 투구 {len(d):,}개, 주심 {d.ump_id.nunique()}명, 경기 {d.game_pk.nunique()}개")
if len(d) < 50000:
    print("경고: 표본이 너무 적습니다. 19번이 제대로 실행됐는지 확인하세요.")

X = d[["plate_x", "zn", "plate_z", "stand_r", "balls", "strikes"]].to_numpy(float)
clf = HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.08, random_state=0)
clf.fit(X, d["strike"].to_numpy())
d["exp"] = clf.predict_proba(X)[:, 1]
d["res"] = d["strike"] - d["exp"]
bd = d[(d.exp >= LOW_P) & (d.exp <= HIGH_P)].copy()
print(f"경계선 판정 {len(bd):,}개 (전체의 {len(bd) / len(d):.0%})")

# ---- 시즌 보정: 리그 전체의 판정 기준은 시즌마다 달라진다(앞/뒤 절반 평균 수준이 +1.80 → −2.39). 주심 효과에는 시즌 평균을 뺀 값을 쓴다.
bd["season"] = pd.to_datetime(bd["game_date"]).dt.year
_sm = bd.groupby("season")["res"].agg(["mean", "size"])
print("[시즌 보정] 경계선 콜 100개당 시즌별 리그 평균 잔차(보정 전): " + ", ".join(f"{int(y)}년 {100 * r['mean']:+.2f}" for y, r in _sm.iterrows()))
bd["res"] = bd["res"] - bd.groupby("season")["res"].transform("mean")

# 존 경계면까지의 거리 (양수 = 존 안쪽)
dist = np.column_stack([bd.plate_x + HALF_PLATE, HALF_PLATE - bd.plate_x,       # 좌 / 우 (포수 시점 x<0 이 좌측)
                        bd.plate_z - bd.sz_bot, bd.sz_top - bd.plate_z])        # 아래 / 위
side = np.abs(dist).argmin(axis=1)
near = np.abs(dist).min(axis=1) <= EDGE_FT
SIDES = ["left", "right", "low", "high"]
for i, s in enumerate(SIDES):
    bd["e_" + s] = np.where(near & (side == i), bd["res"], np.nan)
    bd["e_" + s] = bd["e_" + s] - bd.groupby("season")["e_" + s].transform("mean")   # 방향별도 시즌 평균을 뺌(NaN 은 그대로)


def shrink(x, n, k=None):
    return x * n / (n + (SHRINK_K_ALL if k is None else k))


def summarize(g):
    n = len(g)
    out = {"calls": n, "cs_over_raw": 100 * g.res.mean(), "cs_over": 100 * shrink(g.res.mean(), n, SHRINK_K_ALL)}
    for s in SIDES:
        v = g["e_" + s].dropna()
        out["n_" + s] = len(v)
        out[s] = 100 * shrink(v.mean(), len(v), SHRINK_K_SIDE) if len(v) else 0.0
    return pd.Series(out)


res = bd.groupby(["ump_id", "ump_name"]).apply(summarize, include_groups=False).reset_index()
tot = d.groupby("ump_id").agg(games=("game_pk", "nunique"), all_calls=("strike", "size"),
                              last_game_date=("game_date", "max")).reset_index()
res = res.merge(tot, on="ump_id")
res = res[res.calls >= MIN_BORDER].copy()

# ---- 안정성 검증
print("\n[안정성 검증] 주심 효과(cs_over)가 표본을 나눠도 같은 방향으로 나오는가")
def corr_two(a, b, label):
    ga = a.groupby("ump_id").res.agg(["mean", "size"]); gb = b.groupby("ump_id").res.agg(["mean", "size"])
    j = ga.join(gb, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.size_a >= 100) & (j.size_b >= 100)]
    if len(j) < 20:
        print(f"  {label}: 비교 가능한 주심이 {len(j)}명뿐이라 생략"); return None
    r = np.corrcoef(j.mean_a, j.mean_b)[0, 1]
    print(f"  {label}: 주심 {len(j)}명, 상관계수 r = {r:.2f}")
    return r
r1 = corr_two(bd[(bd.game_pk // 7) % 2 == 0], bd[(bd.game_pk // 7) % 2 == 1], "경기 무작위 반분")
dates = pd.to_datetime(bd.game_date)
cut = dates.sort_values().iloc[len(dates) // 2]
r2 = corr_two(bd[dates < cut], bd[dates >= cut], f"{cut:%Y-%m-%d} 이전/이후")
if (r1 or 0) < 0.3 and (r2 or 0) < 0.3:
    print("  ⚠ 상관이 낮습니다: 주심 효과가 약하거나 잡음일 수 있습니다. 앱에서 참고용 표시로만 쓰세요.")
else:
    print("  → 주심 효과는 표본을 나눠도 유지됩니다 (참고 가치 있음).")

for c in ["cs_over_raw", "cs_over"] + SIDES:
    res[c] = res[c].round(2)
res = res.sort_values("calls", ascending=False)
res.to_csv("umpire_zones.csv", index=False)
print(f"\n저장됨: umpire_zones.csv {res.shape}")
print("가장 넓은 존:", res.nlargest(3, 'cs_over')[["ump_name", "cs_over", "calls"]].to_dict("records"))
print("가장 좁은 존:", res.nsmallest(3, 'cs_over')[["ump_name", "cs_over", "calls"]].to_dict("records"))


# ---- [추가 검증] 앞 절반 → 뒤 절반 예측: 주심 효과가 얼마나 지속되고, 수축(SHRINK_K)이 적절한가
def _half_pred_check(bd_, dates_, cut_, col="res", min_n=100, label="전체 존 경향(cs_over)", k_app=None):
    k_app = SHRINK_K_ALL if k_app is None else k_app
    a = bd_[dates_ < cut_]; b = bd_[dates_ >= cut_]
    ga = a.groupby("ump_id")[col].agg(["mean", "count"]); gb = b.groupby("ump_id")[col].agg(["mean", "count"])
    j = ga.join(gb, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.count_a >= min_n) & (j.count_b >= min_n)]
    if len(j) < 20:
        print(f"  {label}: 비교 가능한 주심 {len(j)}명뿐이라 생략"); return
    wb = j.count_b.values.astype(float)
    xa, yb, na = j.mean_a.values * 100, j.mean_b.values * 100, j.count_a.values.astype(float)
    # 기울기: 뒤 절반 효과 ≈ β × 앞 절반 효과 (가중 최소제곱, 절편 포함). β 가 1 에 가까울수록 효과가 그대로 지속, 0 이면 잡음
    xm = np.average(xa, weights=wb); ym = np.average(yb, weights=wb)
    beta = np.sum(wb * (xa - xm) * (yb - ym)) / np.sum(wb * (xa - xm) ** 2)
    se = np.sqrt(np.sum(wb * (yb - ym - beta * (xa - xm)) ** 2) / max(len(j) - 2, 1) / np.sum(wb * (xa - xm) ** 2))
    r = np.corrcoef(xa, yb)[0, 1]
    print(f"  {label}: 주심 {len(j)}명 · 앞 절반 표본 중앙값 {int(np.median(na))} · 상관 r={r:.2f} · 지속 기울기 β={beta:.2f} ± {se:.2f}")
    print(f"      앱 수축 배수 n/(n+{k_app}) @ 표본 중앙값 = {np.median(na) / (np.median(na) + k_app):.2f}  (β 가 이보다 훨씬 크면 수축이 과함, 작으면 부족)")
    # 앞·뒤 절반의 리그 평균 수준 차이(시즌별 판정 기준 변화)는 주심 효과가 아니므로 각 절반의 평균을 빼고 비교한다
    print(f"      (참고) 두 절반의 주심 평균 수준: 앞 {xm:+.2f} · 뒤 {ym:+.2f} (차이가 크면 시즌별 판정 기준 변화) → 아래 MSE 는 각 절반 평균을 뺀 값 기준")
    out = []
    for K in (0, 300, 600, 1000, 1200, 2000, 3000, 5000, 1e9):
        pred = (xa - xm) * (na / (na + K) if K < 1e9 else 0.0)
        out.append((K, np.average((yb - ym - pred) ** 2, weights=wb)))
    best = min(out, key=lambda t: t[1])
    print("      수축 K 별 뒤 절반 예측 MSE: " + "  ".join(f"K={'∞' if K >= 1e9 else int(K)}:{m:.3f}" + ("*" if K == k_app else "") for K, m in out) + f"   → 최소 K={'∞(효과 없음)' if best[0] >= 1e9 else int(best[0])}")


print("\n[추가 검증] 앞 절반 → 뒤 절반 예측 (날짜 기준 중앙값으로 나눔; 단위 = 경계선 콜 100개당 스트라이크 수)")
_half_pred_check(bd, dates, cut, "res", 100, "전체 존 경향(cs_over)")
for s_, kr in (("left", "좌측 경계"), ("right", "우측 경계"), ("low", "아래 경계"), ("high", "위 경계")):
    _half_pred_check(bd, dates, cut, "e_" + s_, 30, kr, SHRINK_K_SIDE)
print("  ※ 방향별은 경계 콜이 적어(주심당 수십 개) 표본 오차가 큽니다. β≈0 이거나 음수면 그 방향 표시는 잡음입니다.")
