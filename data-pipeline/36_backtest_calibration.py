"""
보정 기울기 개선 — 최종 구성 예측을 사후 보정하면 정확해지는가
------------------------------------------------------------
35번 결과: 최종 구성의 보정 기울기 0.78(1이 이상적). 예측 하위 10%는 실제가 예측보다 높고(.259 → .278) 상위는 잘 맞아,
낮은 쪽 예측이 과하게 극단적이다. 여기서는 예측을 사후에 보정하는 방법들을 비교한다.

방법 (과적합 방지를 위해 보정 함수는 P2b 에서 맞추고, 평가는 P3 에서만 한다)
  · 보정 함수 맞추는 구간 P2b: 표는 P1, 회귀는 P2a 로 만든 최종 구성 예측 (31번 튜닝 구간과 같은 방식)
  · 평가 구간 P3: 표는 P1+P2, 회귀는 P2 전체로 만든 최종 구성 예측 (35번과 같음)
  ① 선형 수축: 예측 = 리그평균 + s × (예측 − 리그평균), s 를 P2b 에서 최소제곱으로
  ② 비대칭 수축: 평균 아래 s_low / 평균 위 s_high
  ③ 단조 보정: 예측을 분위 구간(20개)으로 묶어 실제 평균에 맞추고 단조(증가) 제약을 건 구간별 함수
  ④ (참고) P3 안에서 맞춘 값 — 상한선. 이득이 이보다 훨씬 작으면 보정 방법이 안정적이라는 뜻
출력: 방법별 P2b 에서 맞춘 모수, P3 RMSE · 보정 기울기 · 기본 대비 제곱오차 차이(z), P3 10분위 보정표

    python 36_backtest_calibration.py
산출물: backtest_calibration.csv
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods

B = importlib.import_module("28_backtest_layers")
V = importlib.import_module("31_backtest_variants")
F = importlib.import_module("35_backtest_final")
APP_CFG = F.APP_CFG


def pav(y, w):
    """단조 증가 회귀 (pool adjacent violators). y 는 이미 x 순서로 정렬되어 있어야 한다"""
    y = list(map(float, y)); w = list(map(float, w))
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, c2 = vals.pop(), wts.pop(), cnt.pop()
            v1, w1, c1 = vals.pop(), wts.pop(), cnt.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2)); wts.append(w1 + w2); cnt.append(c1 + c2)
    out = []
    for v, c in zip(vals, cnt):
        out += [v] * c
    return np.array(out)


def fit_monotone(p, y, bins=20):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    px = np.array([p[idx == b].mean() for b in range(bins) if (idx == b).any()])
    yy = np.array([y[idx == b].mean() for b in range(bins) if (idx == b).any()])
    ww = np.array([(idx == b).sum() for b in range(bins) if (idx == b).any()])
    yy = pav(yy, ww)
    return px, yy


def apply_monotone(p, fit):
    px, yy = fit
    return np.interp(p, px, yy)            # 범위 밖은 양 끝 값


def slope_through(x, y):
    """원점(0,0)을 지나는 회귀 기울기"""
    return float((x * y).sum() / (x ** 2).sum())


def run():
    pitch, pa = load_pa()
    for c in ["arm_angle", "on_1b", "on_2b", "on_3b", "outs_when_up", "hit_location", "estimated_ba_using_speedangle"] + [f"fielder_{i}" for i in range(2, 10)]:
        if c in pa.columns:
            pa[c] = pd.to_numeric(pa[c], errors="coerce").astype("float64")
        if c in pitch.columns:
            pitch[c] = pd.to_numeric(pitch[c], errors="coerce").astype("float64")
    for c in ("stand", "p_throws", "events", "bb_type", "type", "if_fielding_alignment"):
        if c in pa.columns:
            pa[c] = pa[c].astype(object).where(pa[c].notna(), None)
        if c in pitch.columns:
            pitch[c] = pitch[c].astype(object).where(pitch[c].notna(), None)
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    c1, c2 = period_cuts(pa)
    P1, P2, P3 = split_periods(pa, c1, c2)
    pit1, pit2, _ = split_periods(pitch, c1, c2)
    k = int(len(P2) * 2 / 3)
    P2a, P2b = P2.iloc[:k].reset_index(drop=True), P2.iloc[k:].reset_index(drop=True)
    P1r = P1.reset_index(drop=True)
    hist = pd.concat([P1, P2]).reset_index(drop=True)
    P3 = P3.reset_index(drop=True)
    print(f"보정 함수를 맞추는 구간 P2b {len(P2b):,}타석 / 평가 P3 {len(P3):,}타석")

    # ---- P2b 예측 (표 P1, 회귀 P2a) ----
    T1 = B.build_tables(P1, pit1, spin_col)
    sc1, m1 = B.fit_model(T1, P2a)
    X1 = V.extra_tables(P1, T1)
    D2 = V.Design(P2b, T1, X1, sc1, m1)
    L2_ = F.compute_layers(P2b, P1r, pa, c1)
    p2 = D2.predict(APP_CFG) + L2_["arm"] + L2_["runner_new"] + L2_["shift_new"]
    ok2, y2, lg2 = D2.ok, D2.y, D2.lg
    # ---- P3 예측 (표 P1+P2, 회귀 P2) ----
    sc2, m2 = B.fit_model(T1, P2)
    T12 = B.build_tables(hist, pd.concat([pit1, pit2]), spin_col)
    X12 = V.extra_tables(hist, T12)
    D3 = V.Design(P3, T12, X12, sc2, m2)
    L3_ = F.compute_layers(P3, hist, pa, c2)
    p3 = D3.predict(APP_CFG) + L3_["arm"] + L3_["runner_new"] + L3_["shift_new"]
    ok3, y3, lg = D3.ok, D3.y, D3.lg
    rm0, sl0, co0 = B.metrics(p3[ok3], y3[ok3])
    rm2, sl2, _ = B.metrics(p2[ok2], y2[ok2])
    print(f"기본(보정 없음): P2b RMSE {rm2:.5f} 기울기 {sl2:.3f} / P3 RMSE {rm0:.5f} 기울기 {sl0:.3f} 상관 {co0:.4f}")

    rows = [dict(방법="보정 없음", P3_rmse=rm0, P3_slope=sl0, 차이=0.0, se=0.0, z=np.nan)]
    results = {}

    # ① 선형 수축 (P2b)
    d2 = (p2 - lg2)[ok2]; e2 = (y2 - lg2)[ok2]
    s_lin = slope_through(d2, e2)
    results["① 선형 수축 s=%.3f" % s_lin] = lg + s_lin * (p3 - lg)
    # ①b 선형(절편 포함): 전체 수준이 구간마다 달라졌는지도 함께 보정
    b_, a_ = np.polyfit(p2[ok2], y2[ok2], 1)
    results["①b 선형(절편 포함) 기울기=%.3f 절편=%+.4f" % (b_, a_)] = a_ + b_ * p3
    # ② 비대칭 수축 (P2b)
    lo = d2 < 0
    s_lo, s_hi = slope_through(d2[lo], e2[lo]), slope_through(d2[~lo], e2[~lo])
    results["② 비대칭 수축 하위 s=%.3f / 상위 s=%.3f" % (s_lo, s_hi)] = lg + np.where(p3 < lg, s_lo, s_hi) * (p3 - lg)
    # ③ 단조 보정 (P2b)
    fit = fit_monotone(p2[ok2], y2[ok2])
    results["③ 단조 구간 보정(20분위)"] = apply_monotone(p3, fit)
    # ④ P3 안에서 맞춘 상한 (참고)
    d3 = (p3 - lg)[ok3]; e3 = (y3 - lg)[ok3]
    s3 = slope_through(d3, e3)
    results["④ [참고·상한] P3에서 맞춘 선형 s=%.3f" % s3] = lg + s3 * (p3 - lg)
    fit3 = fit_monotone(p3[ok3], y3[ok3])
    results["④ [참고·상한] P3에서 맞춘 단조 보정"] = apply_monotone(p3, fit3)

    print("\n[P3 평가] 보정 함수는 P2b 에서 맞춤(④만 P3 안에서)")
    for name, pc in results.items():
        rm, sl, _ = B.metrics(pc[ok3], y3[ok3])
        d, se, z = V.z_vs(p3, pc, y3, ok3)
        mark = "  ◀ 개선" if z < -2 else ""
        print(f"  {name}: RMSE {rm:.5f} · 기울기 {sl:.3f} · 보정 없음 대비 제곱오차 {d:+.6f} (se {se:.6f}, z {z:+.2f}){mark}")
        rows.append(dict(방법=name, P3_rmse=rm, P3_slope=sl, 차이=d, se=se, z=z))
    pd.DataFrame(rows).to_csv("backtest_calibration.csv", index=False, encoding="utf-8-sig")

    # 보정표: 보정 없음 vs 단조 보정(P2b에서 맞춤)
    pc = results["③ 단조 구간 보정(20분위)"]
    df_ = pd.DataFrame({"기본": p3[ok3], "단조보정": pc[ok3], "y": y3[ok3]})
    df_["dec"] = pd.qcut(df_["기본"].rank(method="first"), 10, labels=range(1, 11))
    t = df_.groupby("dec", observed=True).agg(기본예측=("기본", "mean"), 단조보정예측=("단조보정", "mean"), 실제wOBA=("y", "mean"))
    print("\n[P3 10분위 보정표] 기본 예측 / 단조 보정 예측 / 실제 wOBA")
    print(t.to_string(float_format=lambda v: f"{v:.4f}"))
    print("\n  -> backtest_calibration.csv 에도 저장")


if __name__ == "__main__":
    run()
