"""
3회전 페널티(TTOP_GENERIC = +0.0158) 검증
------------------------------------------------------------
앱은 같은 타자를 3번째 이상 상대할 때 예상 xwOBA에 TTOP_GENERIC 을 더한다(이 백테스트 전에는 +0.0158 = 투수 공통 효과의 절반, 결과를 보고 +0.008로 변경).
31번에서는 '없음'과 '공통×0.5'가 사실상 같았다(제곱오차 −0.000477 대 −0.000472). 즉 이 보정이 도움이 된다는 증거는 아직 없다.

여기서는 두 가지를 본다.
  [1] 잔차 분석: 회귀·스플릿·구장까지 반영한 예측(28번 L3, 3회전 전)의 잔차(실제 wOBA − 예측)가 상대 회차(1, 2, 3, 4+)별로 다른가, 선발/불펜별로 다른가.
      '3회전 이상'에서 잔차가 1~2회차보다 높으면(회차 효과) 보정이 필요하고, 그 크기가 보정의 적정값이다.
  [2] 보정 크기 격자: 3회전 이상에 s 를 더했을 때 RMSE 와 현재(0.0158) 대비 제곱오차 차이·z.
  · 투수 공통 효과(원본 구간, 투수 내 비교): 31번과 같은 정의의 값도 같이 출력.
  · 실험 A: 표 P1+P2, 회귀 P2, 평가 P3 / 실험 B: 표 P1, 회귀 P2 앞 2/3, 평가 P2 뒤 1/3.

    python 49_backtest_ttop.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods

B = importlib.import_module("28_backtest_layers")
V = importlib.import_module("31_backtest_variants")
CUR = 0.0158
GRID = [0.0, 0.004, 0.008, 0.012, CUR, 0.020, 0.025, 0.0316, 0.040]


def mean_se(x):
    return (float(np.mean(x)), float(np.std(x, ddof=1) / np.sqrt(len(x)))) if len(x) > 1 else (np.nan, np.nan)


def run_experiment(label, src_pa, src_pitch, fit_pa, ev_pa, spin_col):
    print(f"\n[{label}] 평가 {len(ev_pa):,}")
    T = B.build_tables(src_pa, src_pitch, spin_col)
    sc, m = B.fit_model(T, fit_pa)
    L = B.layer_preds(ev_pa, T, sc, m, today=False)
    ok = L["_ok"].values & ~np.isnan(L["L3"].values)
    ev = ev_pa[ok].copy()
    base = L["L3"].values[ok]
    y = ev["woba"].values
    res = y - base
    face = ev["face_n"].values
    st = ev["is_starter"].values.astype(bool)
    eff = V.pair_delta_curve(src_pa, ["pitcher"], src_pa["face_n"] >= 3, src_pa["face_n"] <= 1)
    print(f"  원본 구간 투수 공통 3회전 효과(투수 내 비교) {eff:+.4f}  (앱 적용 {CUR:+.4f} = ×{CUR / eff:.2f})" if eff else "  공통 효과 계산 불가")

    ref = res[face <= 2]
    print(f"  [1] 잔차(실제 − 예측) 평균, 1~2회차 평균 {ref.mean():+.4f} 대비")
    print(f"      {'구분':<12}{'n':>9}{'잔차 평균':>10}{'1~2회차 대비':>13}{'표준오차':>9}")
    for name, mask in (("1회차", face == 1), ("2회차", face == 2), ("3회차", face == 3), ("4회차+", face >= 4),
                       ("3회차+ 선발", (face >= 3) & st), ("3회차+ 불펜", (face >= 3) & ~st),
                       ("1~2 선발", (face <= 2) & st), ("1~2 불펜", (face <= 2) & ~st)):
        if mask.sum() > 30:
            mu, se = mean_se(res[mask])
            print(f"      {name:<12}{int(mask.sum()):>9,}{mu:>+10.4f}{mu - ref.mean():>+13.4f}{se:>9.4f}")
    # 선발만의 3회차+ 효과 (선발 1~2회차 대비)
    a, b = res[(face >= 3) & st], res[(face <= 2) & st]
    if len(a) > 30 and len(b) > 30:
        d = a.mean() - b.mean(); se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
        print(f"      선발 3회차+ − 1~2회차 = {d:+.4f} ± {se:.4f}  (이 값이 적정 보정 크기에 가깝다)")

    print("  [2] 3회차 이상에 s 를 더한 예측")
    cur_se = (y - (base + np.where(face >= 3, CUR, 0.0))) ** 2
    print(f"      {'s':>8}{'RMSE':>10}{'d_mse(현재 대비)':>18}{'z':>7}")
    for s in GRID:
        e = (y - (base + np.where(face >= 3, s, 0.0))) ** 2
        d = e - cur_se
        z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if abs(s - CUR) > 1e-9 and d.std() > 0 else float("nan")
        tag = " (현재)" if abs(s - CUR) < 1e-9 else (" (없음)" if s == 0 else "")
        print(f"      {s:>8.4f}{np.sqrt(e.mean()):>10.5f}{d.mean():>18.6f}{z:>7.2f}{tag}")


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
