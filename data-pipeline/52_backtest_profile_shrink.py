"""
프로필 값 표본 수축 백테스트 — 타석 수가 적은 선수의 회귀 입력 값을 리그 평균 쪽으로 당기면 나아지는가
------------------------------------------------------------
배경: 05번 프로필(타자 b_ev, 투수 p_evallowed·p_hardhitallowed 등)은 가중 평균 그대로이고 표본 수축이 없다.
      최소 타석을 타자 40 / 투수 60으로 낮춰(44번) 표본이 적은 선수가 앱에 들어오므로, 이들의 값이 튀는지(=수축이 도움이 되는지) 확인한다.

방법 (28·44번과 같은 시간 분할, 시즌 가중치는 현재 값)
  · 수축: x' = (n·x + K·μ) / (n + K)   (n = 원본 구간 타석 수, μ = 타석 수 가중 평균 = 리그 쪽 기준)
  · 변형
      outcome  : 결과·타구 기반 입력만 수축 — b_ev, p_evallowed, p_hardhitallowed  (노이즈가 큰 쪽)
      all      : 위 + 구속·익스텐션(p_velo, p_ext) 까지 수축  (대조군: 투구 특성은 표본이 작아도 안정적이라 수축하면 손해일 것으로 예상)
    K ∈ {25, 50, 100, 200, 400}
  · 적용 방식 두 가지
      retrain : 수축한 프로필로 회귀 계수도 다시 학습 (05번에 넣으면 실제로 일어나는 일)
      apply   : 계수는 수축 없는 프로필로 학습, 예측할 때만 수축값 투입 (구조를 안 건드리는 가벼운 방식)
  · 평가 = 앱 결합(스플릿 0.3 + 회귀 0.7; 회귀는 타자 40·투수 60 이상 프로필만)의 실제 타석 wOBA 대비 RMSE.
    d_mse 는 '수축 없음' 대비 제곱오차 차이(음수면 더 정확), z 는 짝지은 차이의 t 값.
  · 표본 크기별로 나눠서 본다: 적음(타자<80 또는 투수<120 타석), 중간(<300 / <450), 많음. 수축은 표본이 적은 쪽에서만 효과가 있어야 한다.
  · 실험 A: 표 P1+P2, 회귀 P2, 평가 P3.  실험 B: 표 P1, 회귀 P2 앞 2/3, 평가 P2 뒤 1/3.

한계
  · 구종·존 상성(b_vs_arsenal, b_vs_zone)은 이미 표본이 모자라면 타자 전체 xwOBA → 리그 평균으로 대체하는 규칙이 있어 이번에는 수축하지 않는다.
  · n 은 선수의 타석 수이고, 타구속도처럼 타구가 있는 타석만 쓰는 지표의 실제 표본(타구 수)과는 다르다. K 격자가 이 차이를 어느 정도 흡수한다.
  · 개별 타석 잡음이 커서 차이는 작게 나오며, 유의하지 않으면 수축을 넣을 근거가 없다는 뜻이다.

    python 52_backtest_profile_shrink.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

B = importlib.import_module("28_backtest_layers")
M = importlib.import_module("44_backtest_min_samples")
S = importlib.import_module("45_backtest_split_shrink")

NEW_MIN = (40, 60)                 # 앱 현재 프로필 최소 타석 (05번)
KS = [25, 50, 100, 200, 400]
OUTCOME = {"b": ["b_ev"], "p": ["p_evallowed", "p_hardhitallowed"]}
ALL = {"b": ["b_ev"], "p": ["p_evallowed", "p_hardhitallowed", "p_velo", "p_ext"]}
STRATA = [("적음", lambda b, p: (b < 80) | (p < 120)),
          ("중간", lambda b, p: ~((b < 80) | (p < 120)) & ((b < 300) | (p < 450))),
          ("많음", lambda b, p: ~((b < 80) | (p < 120)) & ~((b < 300) | (p < 450)))]


def shrink_prof(prof, n_b, n_p, cols, K):
    """프로필 표(b, p)의 지정 열을 x' = (n x + K μ)/(n+K) 로 수축. μ 는 타석 수 가중 평균."""
    b, p, bpt, bz, league = prof
    b2, p2 = b.copy(), p.copy()
    for df, n, names in ((b2, n_b, cols["b"]), (p2, n_p, cols["p"])):
        nn = n.reindex(df.index).fillna(0.0)
        for c in names:
            x = df[c]
            ok = x.notna() & (nn > 0)
            mu = float((x[ok] * nn[ok]).sum() / nn[ok].sum())
            df[c] = np.where(x.notna(), (nn * x.fillna(mu) + K * mu) / (nn + K), np.nan)
    return (b2, p2, bpt, bz, league)


def paired(se, se0):
    d = se - se0
    sd = d.std(ddof=1)
    return float(d.mean()), (float("nan") if sd == 0 or len(d) < 2 else float(d.mean() / (sd / np.sqrt(len(d)))))


def run_experiment(label, src_pa, src_pitch, fit_pa, ev_pa, spin_col):
    print(f"\n[{label}] 원본 타석 {len(src_pa):,} · 회귀 학습 {len(fit_pa):,} · 평가 {len(ev_pa):,}")
    y = ev_pa["woba"].values
    n_b = src_pa.groupby("batter").size().astype(float)
    n_p = src_pa.groupby("pitcher").size().astype(float)
    bcnt = ev_pa["batter"].map(n_b).fillna(0).values
    pcnt = ev_pa["pitcher"].map(n_p).fillna(0).values
    use = (bcnt >= NEW_MIN[0]) & (pcnt >= NEW_MIN[1])
    lg = float((src_pa[TARGET] * src_pa["season_weight"]).sum() / src_pa["season_weight"].sum())

    T = B.build_tables(src_pa, src_pitch, spin_col)
    sp = M.split_pred(ev_pa, T)
    sc0, m0 = B.fit_model(T, fit_pa)

    def score(Tv, sc, m):
        mp = np.where(use, M.reg_pred(ev_pa, Tv, sc, m), np.nan)
        return (S.blend_app(sp, mp, lg) - y) ** 2

    se = {"수축 없음": score(T, sc0, m0)}
    for name, cols in (("outcome", OUTCOME), ("all", ALL)):
        for K in KS:
            Tk = dict(T)
            Tk["prof"] = shrink_prof(T["prof"], n_b, n_p, cols, K)
            se[f"{name} K={K} apply"] = score(Tk, sc0, m0)
            sck, mk = B.fit_model(Tk, fit_pa)
            se[f"{name} K={K} retrain"] = score(Tk, sck, mk)

    masks = [(nm, f(bcnt, pcnt)) for nm, f in STRATA]
    print("  평가 타석 중 표본 크기: " + " · ".join(f"{nm} {int(mk.sum()):,}({mk.mean():.0%})" for nm, mk in masks))
    base = se["수축 없음"]
    head = f"  {'변형':<22}{'전체 RMSE':>10}{'d_mse':>11}{'z':>7}" + "".join(f"{nm + ' d_mse':>13}{'z':>6}" for nm, _ in masks)
    print(head)
    for k, v in se.items():
        d, z = paired(v, base) if k != "수축 없음" else (0.0, float("nan"))
        line = f"  {k:<22}{np.sqrt(v.mean()):>10.5f}{d:>11.6f}{z:>7.2f}"
        for nm, mk in masks:
            if mk.sum() < 200 or k == "수축 없음":
                line += f"{'-':>13}{'':>6}"
            else:
                dd, zz = paired(v[mk], base[mk])
                line += f"{dd:>13.6f}{zz:>6.2f}"
        print(line)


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
    print("\n읽는 법: 음수 d_mse = 수축이 더 정확. '적음' 열에서만 유의하게 좋아지면 표본 적은 선수에게만 효과가 있다는 뜻.")
    print("         retrain 이 apply 보다 좋으면 05번에 넣을 때 모델을 다시 학습해야 한다는 뜻. 둘 다 유의하지 않으면 수축을 넣을 근거 없음.")


if __name__ == "__main__":
    run()
