"""
최소 표본 기준별 예측 정확도 비교
------------------------------------------------------------
질문: 05번은 타석이 적은 선수(타자 80타석 미만, 투수 120타석 미만)의 프로필을 앱 데이터에서 뺀다. 
      (백테스트의 스플릿 컷오프 MIN_SPLIT_W=20 은 단순화이며, 앱은 컷오프 없이 pa/(pa+150) 수축을 쓴다 — 비교 2는 참고용)
      이 기준을 낮추거나 높이면 미래 타석의 예측이 더 정확해지는가? (모두 백테스트로 정한 값이 아님)

방법 (28번과 같은 시간 분할, 시즌 가중치는 현재 값 그대로)
  · 비교 1 — 프로필(회귀 모델 입력) 최소 타석: 원본 구간 타석 수가 기준에 못 미치는 타자·투수는 회귀 예측을 쓰지 않고(스플릿만, 그것도 없으면 리그 평균) 대체.
    타자:투수 = 80:120 비율로 함께 키우거나 줄임. 평가는 모든 타석(예측값이 없는 타석은 리그 평균).
  · 비교 2 — (참고용, 앱에 없는 규칙) 스플릿 최소 가중 표본(MIN_SPLIT_W): 기준 이상일 때만 손 상대 스플릿을 씀. 표를 기준마다 다시 만듦.
  · 실험 A: 표 P1+P2, 회귀 P2, 평가 P3. 실험 B: 표 P1, 회귀 P2 앞 2/3, 평가 P2 뒤 1/3.
  · 평가 = 실제 타석 wOBA 와의 RMSE. d_mse 는 현재 기준 대비 제곱오차 차이(음수면 더 정확), z 는 짝지은 차이의 t 값.

주의: 프로필을 빼는 기준은 정확도뿐 아니라 '앱에 그 선수가 나오는가'(커버리지)와도 관련됩니다. 기준을 올리면 정확도가 같아도 선수가 빠집니다.
      개별 타석 잡음이 커서 차이가 작게 나오며, 유의하지 않으면 지금 값을 바꿀 근거가 없다는 뜻입니다.

    python 44_backtest_min_samples.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods

B = importlib.import_module("28_backtest_layers")
lk = B.lk

CUR = (80, 120)   # 비교 기준선(이전 값). 05번은 이 결과를 보고 40:60으로 낮췄다
PROFILE_GRID = [(0, 0), (20, 30), (40, 60), (80, 120), (160, 240), (320, 480)]
SPLIT_GRID = [5, 10, 20, 40, 80]


def reg_pred(ev, T, sc, m):
    """회귀 모델 예측 (없으면 NaN)"""
    X = lk.features_of(ev, T["prof"])[B.FEATURES]
    ok = X.notna().all(axis=1).values
    mp = np.full(len(ev), np.nan)
    if ok.any():
        mp[ok] = m.predict(sc.transform(X.values[ok]))
    return mp


def split_pred(ev, T):
    lg = T["lg"]
    bh = pd.Series(list(zip(ev["batter"], ev["p_throws"]))).map(T["bh"]).values
    ps = pd.Series(list(zip(ev["pitcher"], ev["stand"]))).map(T["ps"]).values
    return bh * ps / lg


def blend(split, mp, lg):
    """스플릿·회귀가 둘 다 있으면 평균, 하나면 그 값, 없으면 리그 평균 (28번 L2 와 같은 결합)"""
    out = np.where(np.isnan(split), mp, np.where(np.isnan(mp), split, (split + mp) / 2))
    return np.where(np.isnan(out), lg, out)


def paired(se, se0, is_base):
    d = se - se0
    sd = d.std(ddof=1)
    return float(d.mean()), (float("nan") if is_base or sd == 0 else float(d.mean() / (sd / np.sqrt(len(d)))))


def run_experiment(label, src_pa, src_pitch, fit_pa, ev_pa, spin_col):
    print(f"\n[{label}] 원본 타석 {len(src_pa):,} · 회귀 학습 {len(fit_pa):,} · 평가 {len(ev_pa):,}")
    y = ev_pa["woba"].values
    bcnt = ev_pa["batter"].map(src_pa.groupby("batter").size()).fillna(0).values
    pcnt = ev_pa["pitcher"].map(src_pa.groupby("pitcher").size()).fillna(0).values

    # ---- 비교 1: 프로필 최소 타석 ----
    T = B.build_tables(src_pa, src_pitch, spin_col)
    sc, m = B.fit_model(T, fit_pa)
    mp = reg_pred(ev_pa, T, sc, m)
    sp = split_pred(ev_pa, T)
    lg = T["lg"]
    se_by = {}
    cov = {}
    for mb, mpit in PROFILE_GRID:
        use = (bcnt >= mb) & (pcnt >= mpit)
        mp_k = np.where(use, mp, np.nan)
        se_by[(mb, mpit)] = (blend(sp, mp_k, lg) - y) ** 2
        cov[(mb, mpit)] = float(np.mean(use & ~np.isnan(mp)))
    se_split = (blend(sp, np.full(len(y), np.nan), lg) - y) ** 2
    se0 = se_by[CUR]
    print(f"  비교 1) 프로필 최소 타석 (타자 : 투수) — 평가 타석 {len(y):,}개")
    print(f"  {'기준':<12}{'회귀 사용 비율':>14}{'RMSE':>10}{'d_mse':>11}{'z':>8}")
    for k in PROFILE_GRID:
        d, z = paired(se_by[k], se0, k == CUR)
        tag = " (현재)" if k == CUR else ""
        print(f"  {k[0]:>4} : {k[1]:<4}{tag:<7}{cov[k]:>12.3f}{np.sqrt(se_by[k].mean()):>10.5f}{d:>11.6f}{z:>8.2f}")
    d, z = paired(se_split, se0, False)
    print(f"  {'스플릿만':<12}{0.0:>12.3f}{np.sqrt(se_split.mean()):>10.5f}{d:>11.6f}{z:>8.2f}")

    # 표본이 적은 선수만 따로: 현재 기준 미만인 타석에서 회귀가 도움이 되는가
    low = (bcnt < CUR[0]) | (pcnt < CUR[1])
    if low.sum() > 200:
        se_with = (blend(sp, mp, lg) - y) ** 2
        d, z = paired(se_with[low], se0[low], False)
        print(f"  현재 기준 미만 선수가 낀 타석 {int(low.sum()):,}개에서 '회귀를 써도 되게 했을 때' − '현재'(기준 0:0 해당): "
              f"RMSE {np.sqrt(se_with[low].mean()):.5f} vs {np.sqrt(se0[low].mean()):.5f}, d_mse {d:.6f}, z {z:.2f}")

    # ---- 비교 2: 스플릿 최소 가중 표본 ----
    print("  비교 2) 스플릿 최소 가중 표본 (프로필 기준은 현재)")
    keep = B.MIN_SPLIT_W
    se_s, cov_s = {}, {}
    try:
        for w in SPLIT_GRID:
            B.MIN_SPLIT_W = w
            Tw = B.build_tables(src_pa, src_pitch, spin_col)
            scw, mw = B.fit_model(Tw, fit_pa)
            mpw = reg_pred(ev_pa, Tw, scw, mw)
            spw = split_pred(ev_pa, Tw)
            use = (bcnt >= CUR[0]) & (pcnt >= CUR[1])
            se_s[w] = (blend(spw, np.where(use, mpw, np.nan), Tw["lg"]) - y) ** 2
            cov_s[w] = float(np.mean(~np.isnan(spw)))
    finally:
        B.MIN_SPLIT_W = keep
    print(f"  {'기준(가중)':<12}{'스플릿 있는 비율':>16}{'RMSE':>10}{'d_mse':>11}{'z':>8}")
    for w in SPLIT_GRID:
        d, z = paired(se_s[w], se_s[keep], w == keep)
        tag = " (현재)" if w == keep else ""
        print(f"  {w:>4}{tag:<8}{cov_s[w]:>14.3f}{np.sqrt(se_s[w].mean()):>10.5f}{d:>11.6f}{z:>8.2f}")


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
