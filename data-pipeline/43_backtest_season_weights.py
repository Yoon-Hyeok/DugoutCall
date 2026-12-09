"""
시즌 가중치별 예측 정확도 비교
------------------------------------------------------------
질문: 앱은 최근 시즌일수록 가중합니다(현재 2023/2024/2025/2026 = 0.25/0.5/0.75/1.0). 이 값은 백테스트로 정한 것이 아닙니다.
      가중치를 바꾸면(균등, 더 완만하게, 더 가파르게, 최근 한 시즌만) 미래 타석의 예측이 더 정확해지는가?

방법 (28번과 같은 시간 분할, 표·회귀 모두 가중치를 따라감)
  · 가중치는 '나이'(원본 구간의 가장 최근 시즌과의 차이)별 비율로 정의하고, 가장 최근 시즌 = 0.75 로 맞춰 최소 표본 기준(가중 20 등)이 방식마다 같은 의미가 되게 함.
    현재 방식은 2025 → 0.75 / 2024 → 0.50 / 2023 → 0.25 에 해당.
  · 실험 A: 표는 P1+P2(2023~2025), 회귀는 P2, 평가는 P3(2026). 원본 시즌 3개.
  · 실험 B: 표는 P1(2023~2024), 회귀는 P2 앞 2/3, 평가는 P2 뒤 1/3. 원본 시즌 2개 (나이 0·1 비율만 작용).
  · 평가 = 실제 타석 wOBA 와의 RMSE (모든 방식이 같은 타석, 같은 동일 가중). L1 손 상대 스플릿, L2 스플릿+회귀(앱 결합).
    d_mse 는 현재 방식 대비 제곱오차 차이(음수면 더 정확), z 는 타석 단위 짝지은 차이의 t 값(|z|>2 면 유의).

주의: 개별 타석 결과는 잡음이 커서 차이가 아주 작게 나옵니다. 유의하지 않으면 '지금 값을 바꿀 근거가 없다'는 결론입니다.
      표본 수가 늘면 가중치 영향이 줄어드는 선수(타석 많은 주전)와 커지는 선수(표본 적은 선수)가 섞여 있습니다.

    python 43_backtest_season_weights.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods

B = importlib.import_module("28_backtest_layers")

LATEST_W = 0.75
# 나이 0(가장 최근 시즌), 1, 2 의 상대 비율
SCHEMES = [
    ("현재 (1 : .67 : .33)", (1.0, 2 / 3, 1 / 3)),
    ("균등 (1 : 1 : 1)", (1.0, 1.0, 1.0)),
    ("완만 (1 : .83 : .67)", (1.0, 5 / 6, 2 / 3)),
    ("가파름 (1 : .5 : .25)", (1.0, 0.5, 0.25)),
    ("더 가파름 (1 : .3 : .09)", (1.0, 0.3, 0.09)),
    ("최근 1시즌만 (1 : 0 : 0)", (1.0, 0.0, 0.0)),
]


def with_weights(df, ratios, latest):
    """원본 구간 df 의 season_weight 를 나이별 비율로 다시 정함 (latest = 그 구간의 가장 최근 시즌)"""
    d = df.copy()
    season = pd.to_datetime(d["game_date"]).dt.year
    age = (latest - season).clip(lower=0).astype(int)
    r = np.array(list(ratios) + [0.0] * 10)
    d["season_weight"] = LATEST_W * r[age.values]
    return d


def squared_err(L, y, key):
    return (L[key].values - y) ** 2


def run_experiment(label, src_pa, src_pitch, fit_pa, ev_pa, spin_col):
    yrs = pd.to_datetime(src_pa["game_date"]).dt.year.value_counts()
    seasons = [int(x) for x in sorted(yrs.index)]
    # 구간 끝에 걸친 개막 직후 몇 경기가 '가장 최근 시즌'으로 잡히지 않도록, 타석이 충분한(최대 시즌의 20% 이상) 시즌 중 가장 최근을 기준으로 함
    latest = int(max(y for y in yrs.index if yrs[y] >= 0.2 * yrs.max()))
    print(f"\n[{label}] 원본 시즌 {seasons} (가장 최근 {latest}) · 회귀 학습 타석 {len(fit_pa):,} · 평가 타석 {len(ev_pa):,}")
    y = ev_pa["woba"].values
    preds = {}
    for name, ratios in SCHEMES:
        sp, spp = with_weights(src_pa, ratios, latest), with_weights(src_pitch, ratios, latest)
        fp = with_weights(fit_pa, ratios, latest)
        T = B.build_tables(sp, spp, spin_col)
        sc, m = B.fit_model(T, fp)
        L = B.layer_preds(ev_pa, T, sc, m, today=False)
        preds[name] = L[["L1", "L2", "_ok"]].copy()
        print(f"  {name} 완료")
    ok = np.ones(len(ev_pa), dtype=bool)
    for L in preds.values():
        ok &= L["_ok"].values & ~np.isnan(L["L1"].values) & ~np.isnan(L["L2"].values)
    print(f"  공통 평가 타석 {int(ok.sum()):,}개 (예측값이 있는 비율: "
          + " · ".join(f"{n.split(' (')[0]} {np.mean(L['_ok'].values & ~np.isnan(L['L2'].values)):.3f}" for n, L in preds.items()) + ")")
    base = SCHEMES[0][0]
    rows = []
    for name, _ in SCHEMES:
        r = {"방식": name}
        for key in ("L1", "L2"):
            se = squared_err(preds[name], y, key)[ok]
            se0 = squared_err(preds[base], y, key)[ok]
            d = se - se0
            r[f"{key} RMSE"] = float(np.sqrt(se.mean()))
            r[f"{key} d_mse"] = float(d.mean())
            r[f"{key} z"] = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if name != base and d.std() > 0 else float("nan")
        rows.append(r)
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
    return t


def run():
    pitch, pa = load_pa()
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    c1, c2 = period_cuts(pa)
    P1, P2, P3 = split_periods(pa, c1, c2)
    pit1, pit2, _ = split_periods(pitch, c1, c2)
    print(f"구간: P1 ~{pd.Timestamp(c1).date()} / P2 ~{pd.Timestamp(c2).date()} / P3 이후 | 타석 P1 {len(P1):,} · P2 {len(P2):,} · P3 {len(P3):,}")

    # 실험 A: 표 P1+P2 → 평가 P3
    run_experiment("실험 A: 표 P1+P2, 회귀 P2, 평가 P3", pd.concat([P1, P2]), pd.concat([pit1, pit2]), P2, P3, spin_col)

    # 실험 B: 표 P1 → 평가 P2 뒤 1/3
    k = int(len(P2) * 2 / 3)
    run_experiment("실험 B: 표 P1, 회귀 P2 앞 2/3, 평가 P2 뒤 1/3", P1, pit1, P2.iloc[:k], P2.iloc[k:], spin_col)


if __name__ == "__main__":
    run()
