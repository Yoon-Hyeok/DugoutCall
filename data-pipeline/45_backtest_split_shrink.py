"""
스플릿 수축 상수(K)와 최소 표본 컷오프 비교 — 앱과 같은 방식(수축)으로
------------------------------------------------------------
질문: 앱은 손 상대 스플릿을 pa/(pa+150) 비중으로 선수 전체 xwOBA 쪽에 수축해서 쓴다(shrinkSplit).
      매치업 예측(타자 스플릿 × 투수 스플릿 / 리그 평균)에서 K=150 이 맞는가? 수축 위에 최소 표본 컷오프를 더하면 나아지는가?
      (29번은 라인업용 단일 스플릿으로만 K를 검증했다.)

방법 (28번과 같은 시간 분할, 시즌 가중치는 현재 값)
  · 타자: 전체 평균 b0, 손 상대 스플릿 평균 bs, 원본 타석 수 n  →  b = b0 + (bs − b0)·n/(n+K)
    투수: 전체 평균 p0, 상대 타석 손 스플릿 pS  →  같은 식.   예측 = b·p / 리그 평균
  · L1 = 스플릿 예측만(없으면 리그 평균), L2 = 앱 결합(스플릿 0.3 + 회귀 0.7, 하나만 있으면 그 값; 회귀는 80:120 프로필 기준 적용).
  · 설정: K ∈ {0, 25, 50, 100, 150(현재), 300, 600, 1200} / K=150 에 컷오프(원본 타석 n < 기준이면 스플릿 없음) {5, 10, 20, 40, 80} / 수축 없이(K=0) 컷오프 20·40(28·44번 방식).
  · d_mse 는 현재(K=150, 컷오프 없음) 대비 제곱오차 차이(음수면 더 정확), z 는 짝지은 차이의 t 값.

    python 45_backtest_split_shrink.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

B = importlib.import_module("28_backtest_layers")
M = importlib.import_module("44_backtest_min_samples")

CUR = (150, 0)
CONFIGS = ([(k, 0) for k in (0, 25, 50, 100, 150, 300, 600, 1200)]
           + [(150, c) for c in (5, 10, 20, 40, 80)]
           + [(0, 20), (0, 40)])


def agg(src, keys):
    t = src.assign(_x=src[TARGET] * src["season_weight"])
    g = t.groupby(keys).agg(x=("_x", "sum"), w=("season_weight", "sum"), n=("_x", "size"))
    g["m"] = g["x"] / g["w"]
    return g


def lookup(g, ev, k1, k2=None):
    if k2 is None:
        return ev[k1].map(g["m"]).values, ev[k1].map(g["n"]).values
    keys = pd.Series(list(zip(ev[k1], ev[k2])))
    return keys.map(g["m"]).values, keys.map(g["n"]).values


def shrunk(m, n, base, K, minn):
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(K == 0, 1.0, n / (n + K))
    out = base * (1 - w) + m * w
    bad = np.isnan(m) | np.isnan(n) | np.isnan(base) | (n < minn)
    return np.where(bad, np.nan, out)


SPLIT_WEIGHT = 0.3   # 앱 App.jsx SPLIT_WEIGHT: 스플릿 0.3 / 회귀 모델 0.7 (28·44번의 0.5/0.5 와 다름)


def blend_app(split, mp, lg, w=SPLIT_WEIGHT):
    out = np.where(np.isnan(split), mp, np.where(np.isnan(mp), split, w * split + (1 - w) * mp))
    return np.where(np.isnan(out), lg, out)


def run_experiment(label, src_pa, src_pitch, fit_pa, ev_pa, spin_col):
    print(f"\n[{label}] 원본 타석 {len(src_pa):,} · 회귀 학습 {len(fit_pa):,} · 평가 {len(ev_pa):,}")
    y = ev_pa["woba"].values if "woba" in ev_pa else ev_pa[TARGET].values
    T = B.build_tables(src_pa, src_pitch, spin_col)
    sc, m = B.fit_model(T, fit_pa)
    mp = M.reg_pred(ev_pa, T, sc, m)
    bcnt = ev_pa["batter"].map(src_pa.groupby("batter").size()).fillna(0).values
    pcnt = ev_pa["pitcher"].map(src_pa.groupby("pitcher").size()).fillna(0).values
    mp = np.where((bcnt >= M.CUR[0]) & (pcnt >= M.CUR[1]), mp, np.nan)
    lg = float((src_pa[TARGET] * src_pa["season_weight"]).sum() / src_pa["season_weight"].sum())

    bo, bsp = agg(src_pa, "batter"), agg(src_pa, ["batter", "p_throws"])
    po, psp = agg(src_pa, "pitcher"), agg(src_pa, ["pitcher", "stand"])
    b0, _ = lookup(bo, ev_pa, "batter")
    p0, _ = lookup(po, ev_pa, "pitcher")
    bm, bn = lookup(bsp, ev_pa, "batter", "p_throws")
    pm, pn = lookup(psp, ev_pa, "pitcher", "stand")

    se1, se2, cov = {}, {}, {}
    for K, c in CONFIGS:
        proj = shrunk(bm, bn, b0, K, c) * shrunk(pm, pn, p0, K, c) / lg
        se1[(K, c)] = (np.where(np.isnan(proj), lg, proj) - y) ** 2
        se2[(K, c)] = (blend_app(proj, mp, lg) - y) ** 2
        cov[(K, c)] = float(np.mean(~np.isnan(proj)))
    has = ~np.isnan(mp)
    print(f"  회귀 값이 있는 타석 {int(has.sum()):,}개({has.mean():.3f}). 'L2*' 열은 이 타석만 (스플릿을 빼도 앱에 회귀 값이 남는 경우)")
    print(f"  {'K : 컷오프':<16}{'스플릿 있는 비율':>14}{'L1 RMSE':>10}{'L1 d_mse':>11}{'L1 z':>7}{'L2 RMSE':>10}{'L2 d_mse':>11}{'L2 z':>7}{'L2* d_mse':>11}{'L2* z':>7}")
    for k in CONFIGS:
        d1, z1 = M.paired(se1[k], se1[CUR], k == CUR)
        d2, z2 = M.paired(se2[k], se2[CUR], k == CUR)
        d3, z3 = M.paired(se2[k][has], se2[CUR][has], k == CUR)
        tag = " (현재)" if k == CUR else ""
        print(f"  {k[0]:>4} : {k[1]:<4}{tag:<7}{cov[k]:>10.3f}{np.sqrt(se1[k].mean()):>12.5f}{d1:>11.6f}{z1:>7.2f}"
              f"{np.sqrt(se2[k].mean()):>10.5f}{d2:>11.6f}{z2:>7.2f}{d3:>11.6f}{z3:>7.2f}")


def run():
    pitch, pa = load_pa()
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    c1, c2 = period_cuts(pa)
    P1, P2, P3 = split_periods(pa, c1, c2)
    pit1, pit2, _ = split_periods(pitch, c1, c2)
    print(f"구간: P1 ~{pd.Timestamp(c1).date()} / P2 ~{pd.Timestamp(c2).date()} / P3 이후 | 타석 P1 {len(P1):,} · P2 {len(P2):,} · P3 {len(P3):,}")
    run_experiment("실험 A: 표 P1+P2, 회귀 P2, 평가 P3", pd.concat([P1, P2]), pd.concat([pit1, pit2]), P2, P3, spin_col)
    k = int(len(P2) * 2 / 3)
    run_experiment("실험 B: 표 P1, 회귀 P2 앞 2/3, 평가 P2 뒤 1/3", P1, pit1, P2.iloc[:k], P2.iloc[k:], spin_col)


if __name__ == "__main__":
    run()
