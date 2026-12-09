"""
득점권 효과 신뢰도 검증 (split-half)
------------------------------------------------------------
"선수마다 득점권에서 평소와 다르게 치고/던진다"는 차이(득점권 xwOBA − 그 외 xwOBA)가
실력으로 유지되는 성질인지, 운(표본 노이즈)인지를 직접 확인합니다.

방법
  1) 경기를 무작위로 둘로 나눕니다 (game_pk 해시, 시드 5번 반복).
  2) 각 선수의 "득점권 차이"를 반쪽마다 따로 계산해, 두 반쪽 값의 상관(r)을 봅니다.
     실력이면 r 이 크고, 운이면 0 에 가깝습니다.
  3) 비교용(대조군): 같은 선수의 득점권 표시를 무작위로 섞어도 r 이 거의 0 이어야 검증이 맞게 돌아간 것입니다.
  4) Spearman-Brown 으로 전체 표본의 신뢰도 R = 2r/(1+r) 를 구하고,
     수축 상수 K (값 × n/(n+K)) 를 추천합니다:  K ≈ n_중앙값 × (1−R)/R   (n = 득점권 타석 수)
     R 이 0 이하면 "효과 없음 → 앱에서 빼는 것을 고려"로 표시합니다.
  * 타자(batter)·투수(pitcher) 각각 계산합니다.

    python 26_risp_reliability.py
입력: statcast_raw_*.parquet     (10번과 같은 입력)
산출물: risp_reliability.csv (요약)   — 앱 데이터에는 영향 없음 (참고용 검증)
"""
import numpy as np
import pandas as pd
from season_weighting import load_combined_statcast

SEEDS = 5
MIN_RISP, MIN_NORMAL = 15, 30    # 반쪽마다 이 타석 수 이상인 선수만 비교
RNG = np.random.default_rng(0)


def last_pitch_pa(df):
    df = df.dropna(subset=["estimated_woba_using_speedangle"])
    pa = df.sort_values("pitch_number").groupby(["game_pk", "at_bat_number"]).tail(1).copy()
    pa["risp"] = pa["on_2b"].notna() | pa["on_3b"].notna()
    return pa[["game_pk", "batter", "pitcher", "risp", "estimated_woba_using_speedangle"]].rename(columns={"estimated_woba_using_speedangle": "x"})


def deltas(pa, who):
    """선수별 (득점권 평균 − 그 외 평균), 득점권/그 외 타석 수"""
    g = pa.groupby([who, "risp"])["x"].agg(["mean", "size"]).unstack("risp")
    out = pd.DataFrame({
        "delta": g[("mean", True)] - g[("mean", False)],
        "n_risp": g[("size", True)], "n_norm": g[("size", False)],
    })
    return out.dropna()


def half_corr(pa, who, seed, shuffle=False):
    p = pa.copy()
    if shuffle:   # 대조군: 선수 안에서 득점권 표시를 섞음
        p["risp"] = p.groupby(who)["risp"].transform(lambda s: RNG.permutation(s.values))
    h = ((p["game_pk"].astype("int64") * 2654435761 + seed * 40503) // 7) % 2
    a, b = deltas(p[h == 0], who), deltas(p[h == 1], who)
    ok = (a.n_risp >= MIN_RISP) & (a.n_norm >= MIN_NORMAL)
    a = a[ok]
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j.n_risp_b >= MIN_RISP) & (j.n_norm_b >= MIN_NORMAL)]
    if len(j) < 30:
        return np.nan, len(j)
    return float(np.corrcoef(j.delta_a, j.delta_b)[0, 1]), len(j)


def main():
    df = load_combined_statcast()
    if "game_type" in df.columns:
        df = df[df["game_type"] == "R"].copy()
    pa = last_pitch_pa(df)
    rows = []
    for who, label in (("batter", "타자"), ("pitcher", "투수")):
        full = deltas(pa, who)
        full = full[(full.n_risp >= MIN_RISP * 2) & (full.n_norm >= MIN_NORMAL * 2)]
        n_med = float(full.n_risp.median())
        rs, ns = zip(*[half_corr(pa, who, s) for s in range(SEEDS)])
        rc, _ = zip(*[half_corr(pa, who, s, shuffle=True) for s in range(2)])
        r = float(np.nanmean(rs)); r0 = float(np.nanmean(rc)); n_pair = int(np.nanmean(ns))
        R = 2 * r / (1 + r) if r > -1 else np.nan
        if np.isnan(R) or R <= 0.02 or r < 2 / np.sqrt(max(n_pair, 1)):   # 상관이 우연 범위(±2/√N) 안이면 0 과 구분 불가
            K, verdict = np.inf, "효과 없음/구분 불가(운) → 앱에서 빼는 것을 고려"
        else:
            K = n_med * (1 - R) / R
            verdict = "약함 → 강하게 수축" if R < 0.3 else ("보통 → 수축 사용" if R < 0.6 else "꽤 안정적")
        print(f"[{label}] 비교 선수 {n_pair}명 · 반쪽 상관 r={r:+.3f} (대조군 {r0:+.3f}) · 전체 신뢰도 R={R:.3f} · 득점권 타석 중앙값 {n_med:.0f}")
        print(f"       추천 수축 K ≈ {('∞' if np.isinf(K) else f'{K:.0f}')}  →  {verdict}")
        rows.append({"who": who, "n_players": n_pair, "split_half_r": round(r, 4), "control_r": round(r0, 4),
                     "reliability_R": round(R, 4) if not np.isnan(R) else None, "n_risp_median": n_med,
                     "recommended_K": None if np.isinf(K) else round(K), "verdict": verdict})
    pd.DataFrame(rows).to_csv("risp_reliability.csv", index=False)
    print("저장됨: risp_reliability.csv")


if __name__ == "__main__":
    main()
