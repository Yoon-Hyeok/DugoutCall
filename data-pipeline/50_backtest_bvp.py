"""
상대전적(BvP) 블렌딩 검증 (앱: 표본 비례 수축 K=500, 타석 5 이상인 쌍만)
------------------------------------------------------------
앱은 예상 xwOBA를 value·(1−w) + 상대전적 xwOBA·w 로 섞는다. w = pa/(pa+500).
31번에서 K=50은 '안 씀'보다 나빴고 K=500부터는 차이가 없었다. 즉 사실상 쓰지 않는데 근거가 약한 상태이므로 다음을 본다.
  [1] 회귀: 상대전적 편차(상대전적 xwOBA − 예측)가 잔차(실제 wOBA − 예측)를 설명하는가. 기울기 β 가 적정 블렌딩 비중이다.
      타석 수(5~9 / 10~19 / 20+)별로도 본다. 앱의 평균 w 와 비교.
  [2] K 격자: 안 씀 / 100 / 200 / 500(현재) / 1000 / 2000 / 5000 의 RMSE, 현재 대비 제곱오차 차이·z (BvP 쌍이 있는 타석만 / 전체).
  · 상대전적은 원본 구간(가중 없음)에서만 만든다 → 평가 구간 타석과 겹치지 않는다.
  · 실험 A: 표 P1+P2, 회귀 P2, 평가 P3 / 실험 B: 표 P1, 회귀 P2 앞 2/3, 평가 P2 뒤 1/3.

    python 50_backtest_bvp.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

B = importlib.import_module("28_backtest_layers")
MIN_BVP_PA = 5
CUR_K = 500
GRID = [None, 100, 200, 500, 1000, 2000, 5000]


def run_experiment(label, src_pa, src_pitch, fit_pa, ev_pa, spin_col):
    print(f"\n[{label}] 평가 {len(ev_pa):,}")
    T = B.build_tables(src_pa, src_pitch, spin_col)
    sc, m = B.fit_model(T, fit_pa)
    L = B.layer_preds(ev_pa, T, sc, m, today=False)
    ok = L["_ok"].values & ~np.isnan(L["L3"].values)
    ev = ev_pa[ok]
    base = L["L3"].values[ok]
    y = ev["woba"].values
    bp = src_pa.groupby(["batter", "pitcher"]).agg(x=(TARGET, "mean"), n=(TARGET, "size"))
    key = pd.MultiIndex.from_arrays([ev["batter"].values, ev["pitcher"].values])
    bx = bp["x"].reindex(key).values
    bn = np.nan_to_num(bp["n"].reindex(key).values)
    has = (bn >= MIN_BVP_PA) & ~np.isnan(bx)
    print(f"  상대전적이 있는 평가 타석(원본 구간 {MIN_BVP_PA}타석 이상): {int(has.sum()):,} / {len(y):,} ({has.mean():.1%}), 평균 원본 타석 수 {bn[has].mean():.1f}")

    # [1] 회귀
    dev = bx[has] - base[has]
    res = y[has] - base[has]
    def slope(d, r):
        X = np.column_stack([np.ones(len(d)), d])
        coef, *_ = np.linalg.lstsq(X, r, rcond=None)
        resid = r - X @ coef
        cov = resid.var(ddof=2) * np.linalg.inv(X.T @ X)
        return coef[1], float(np.sqrt(cov[1, 1]))
    b, se = slope(dev, res)
    w_app = (bn[has] / (bn[has] + CUR_K)).mean()
    print(f"  [1] 잔차 = a + β·(상대전적 − 예측): β = {b:+.4f} ± {se:.4f}   (앱 평균 w = {w_app:.4f})")
    for lo, hi in ((5, 9), (10, 19), (20, 10 ** 6)):
        mk = (bn[has] >= lo) & (bn[has] <= hi)
        if mk.sum() > 500:
            bb, ss = slope(dev[mk], res[mk])
            wa = (bn[has][mk] / (bn[has][mk] + CUR_K)).mean()
            print(f"      원본 {lo}~{(hi if hi < 10 ** 6 else '+')}타석 n={int(mk.sum()):>7,}: β = {bb:+.4f} ± {ss:.4f}   (앱 평균 w {wa:.4f})")

    # [2] K 격자
    def pred(K):
        if K is None:
            return base
        w = np.where(has, bn / (bn + K), 0.0)
        return np.where(has, base * (1 - w) + np.nan_to_num(bx) * w, base)
    cur_e = (y - pred(CUR_K)) ** 2
    print(f"  [2] K 격자 (전체 타석 기준 / BvP 쌍이 있는 타석만)")
    print(f"      {'K':>8}{'RMSE(전체)':>12}{'d_mse':>11}{'z':>7}{'| 쌍 있는 타석 d_mse':>22}{'z':>7}")
    for K in GRID:
        e = (y - pred(K)) ** 2
        d = e - cur_e
        z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if K != CUR_K and d.std() > 0 else float("nan")
        dh = d[has]
        zh = float(dh.mean() / (dh.std(ddof=1) / np.sqrt(len(dh)))) if K != CUR_K and dh.std() > 0 else float("nan")
        tag = " (현재)" if K == CUR_K else (" (안 씀)" if K is None else "")
        print(f"      {str(K):>8}{np.sqrt(e.mean()):>12.5f}{d.mean():>11.6f}{z:>7.2f}{dh.mean():>14.6f}{zh:>7.2f}{tag}")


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
