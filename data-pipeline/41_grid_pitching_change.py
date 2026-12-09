"""
투수 교체 검토 규칙의 기준값 격자 탐색 (30번의 판단 시점 표를 재사용)
------------------------------------------------------------
30번이 만든 "각 타석 직전의 판단 상태 + 실제로 투수가 교체됐는가"를 P3 구간에서 가져와 앱 규칙의 상수를 바꿔 본다.
※ 대안 투수와의 xwOBA 차이(요구 개선폭 0.02, 상한 0.12)는 불펜 구성을 복원할 수 없어 검증하지 못한다.
   여기서 검증하는 것은 '요구 개선폭이 얼마나 빨리 낮아지는가'(투구수·이닝의 비중, 하한)와 '검토를 띄우는 문턱'(투구수, LI, 이닝)이다.

[A] 선발 요구 개선폭의 결합식  combined = pitchRatio^w × inningRatio^(1−w)  (앱: w=0.7, 투구수 하한 0.12, 이닝 하한 0.3)
    - 점수 = w·ln pitchRatio + (1−w)·ln inningRatio (클수록 요구 개선폭이 낮아짐) 가 실제 교체를 얼마나 잘 순서 매기는가(AUC)를 w 별로 비교
    - 로지스틱 회귀로 ln(투구수)·ln(이닝)의 계수 비를 구해 '데이터가 말하는 w' 를 추정
[B] 선발 검토 문턱 격자: 투구수 '많음' 기준, 일반 LI 문턱, 5회 전 LI 문턱, 5회 전 기준 이닝
[C] 불펜 검토 문턱 격자: 투구수 '많음' 기준, LI 문턱
각 칸: 검토 비율 / 정밀도 / 기준 교체율 대비 리프트 / 재현율.  (앱 값에 ← 표시)

실행:  python 41_grid_pitching_change.py     (statcast_raw_*.parquet 필요)
"""
import importlib
import numpy as np
import pandas as pd

APP = dict(high_st=90, high_rp=20, lev=8, early_lev=16, early_inn=5)


def auc(score, y):
    r = pd.Series(score).rank().values
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 > 0 and n0 > 0 else np.nan


def rule(d, high_st=90, high_rp=20, lev=8, early_lev=16, early_inn=5):
    """앱 '교체 검토' 조건(대안 차이 조건 제외). 30번 app_rule 과 같은 구조에 상수를 인자로 뺀 것"""
    st = (d["role"] == "선발").values
    high = np.where(st, d["pitches"].values >= high_st, d["pitches"].values >= high_rp)
    early = st & (d["inning"].values < early_inn) & ~high
    bypass = ~early & high
    eff_min = np.where(st & (d["inning"].values < early_inn), early_lev, lev)
    return (d["inning"].values >= 3) & ((d["lev"].values >= eff_min) | bypass)


def stats(f, y):
    p = y[f].mean() if f.sum() else np.nan
    return f.mean(), p, (p / y.mean() if f.sum() else np.nan), (f[y == 1].mean() if (y == 1).sum() else np.nan)


def table(d, role, rows, label, key):
    m = (d["role"] == role).values
    dd = d[m]; y = dd["pulled"].values
    print(f"\n  {label} ({role}, 판단 {len(dd):,}, 기준 교체율 {y.mean():.1%})")
    print("    " + f"{key:<22} 검토비율  정밀도  리프트  재현율")
    for name, kw in rows:
        a = dict(APP); a.update(kw)
        f, p, lift, rec = stats(rule(dd, **a), y)
        mark = "  ←" if all(a[k] == APP[k] for k in kw) else ""
        print(f"    {name:<22} {f:7.1%}  {p:6.1%}  {lift:5.2f}x  {rec:6.1%}{mark}")


def grid(d):
    st = d[d["role"] == "선발"].copy()
    y = st["pulled"].values
    print(f"\n[A] 선발 요구 개선폭 결합식 — 판단 {len(st):,}, 교체율 {y.mean():.1%}")
    lp = np.log(np.maximum(st["pitches"].values / 80.0, 0.12)); li = np.log(np.maximum(st["inning"].values / 7.0, 0.3))
    print("  w(투구수 비중)   AUC(w·ln투구수비 + (1−w)·ln이닝비 가 클수록 교체)")
    best = None
    for w in (0.0, 0.3, 0.5, 0.7, 0.85, 1.0):
        a = auc(w * lp + (1 - w) * li, y)
        best = (w, a) if best is None or a > best[1] else best
        print(f"    {w:4.2f}            {a:.4f}" + ("  ← 앱" if w == 0.7 else ""))
    print(f"  → AUC 최대 w = {best[0]:.2f}")
    print("  하한 변화(앱: 투구수비 0.12, 이닝비 0.3, w=0.7)")
    for pf, inf_ in ((0.0001, 0.0001), (0.12, 0.3), (0.3, 0.5), (0.5, 0.7)):
        lp2 = np.log(np.maximum(st["pitches"].values / 80.0, pf)); li2 = np.log(np.maximum(st["inning"].values / 7.0, inf_))
        print(f"    하한 투구수 {pf:<6} 이닝 {inf_:<6} AUC {auc(0.7 * lp2 + 0.3 * li2, y):.4f}" + ("  ← 앱" if (pf, inf_) == (0.12, 0.3) else ""))
    try:
        from sklearn.linear_model import LogisticRegression
        X = np.column_stack([np.log(np.maximum(st["pitches"].values, 1) / 80.0), np.log(np.maximum(st["inning"].values, 1) / 7.0)])
        m = LogisticRegression(C=1e6, max_iter=500).fit(X, y)
        b1, b2 = m.coef_[0]
        print(f"  로지스틱: ln(투구수) 계수 {b1:+.2f}, ln(이닝) 계수 {b2:+.2f} → 데이터가 말하는 투구수 비중 w ≈ {b1 / (b1 + b2):.2f} (앱 0.70)")
    except ImportError:
        pass

    print("\n[B] 선발 검토 문턱 격자")
    table(d, "선발", [(f"투구수 많음 ≥{x}", dict(high_st=x)) for x in (80, 85, 90, 95, 100, 105)], "투구수 '많음' 기준", "기준")
    table(d, "선발", [(f"일반 LI 문턱 {x}", dict(lev=x)) for x in (6, 8, 10, 12, 14)], "일반 상황 중요도 문턱", "기준")
    table(d, "선발", [(f"5회 전 LI 문턱 {x}", dict(early_lev=x)) for x in (8, 12, 16, 20, 24)], "5회 전 상황 중요도 문턱", "기준")
    table(d, "선발", [(f"5회 전 기준 {x}회", dict(early_inn=x)) for x in (3, 4, 5, 6)], "'5회 전' 기준 이닝", "기준")

    print("\n[C] 불펜 검토 문턱 격자")
    table(d, "불펜", [(f"투구수 많음 ≥{x}", dict(high_rp=x)) for x in (10, 15, 20, 25, 30)], "투구수 '많음' 기준", "기준")
    table(d, "불펜", [(f"LI 문턱 {x}", dict(lev=x)) for x in (6, 8, 10, 12, 14)], "상황 중요도 문턱", "기준")


def main():
    from backtest_common import load_pa, period_cuts, TARGET
    M = importlib.import_module("30_backtest_pitching_change")
    TOP, T_LINE = M.TOP, M.T_LINE
    pitch, pa_f = load_pa()
    _, c2 = period_cuts(pa_f)
    hist = pa_f[pa_f["game_date"] < c2]; pit_hist = pitch[pitch["game_date"] < c2]
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    tables = TOP.build_tables(hist, pit_hist, spin_col)
    w_ = hist["season_weight"]
    base_x = ((hist[TARGET] * w_).groupby(hist["pitcher"]).sum() / w_.groupby(hist["pitcher"]).sum()).to_dict()
    bat_rate = ((hist[TARGET] * w_).groupby(hist["batter"]).sum() / w_.groupby(hist["batter"]).sum()).to_dict()
    test_pitch = pitch[pitch["game_date"] >= c2]
    st = T_LINE.starters_table(test_pitch)
    slot_lookup = {(g, t, b): s for g, t, b, s in zip(st["game_pk"], st["batting_team"], st["batter"], st["slot"])}
    ev = M.build_events(test_pitch)
    d = M.decision_rows(ev, tables, slot_lookup, base_x, bat_rate, tables["lg"])
    d = d[d["inning"] >= 1].copy()
    print(f"평가 구간 P3: 판단 시점 {len(d):,}, 실제 교체 {int(d['pulled'].sum()):,} ({d['pulled'].mean():.1%})")
    grid(d)


if __name__ == "__main__":
    main()
