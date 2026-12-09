"""
(34번) 시프트·수비 층 PA 단위 검증

33번 결과: 수비 계수는 다음 구간 타구를 잘 예측했고(기울기 0.92) 시프트는 타자별 재현성이 약했다(상관 0.14).
여기서는 앱과 같은 방식(PA 단위)으로 '실제로 얼마나 곱해서 쓰면 가장 정확한가'를 직접 구한다.
  · 수비: 앱 방식 = 타자 타구 방향 비율 × 포지션별 수비 계수 합 × 배율(앱 0.3, 상한 ±0.015). 배율·상한 격자 + 최적 배율(회귀)
  · 시프트: 앱 방식(타자별 xwOBA 시프트−정상 차이) / 실제 결과 기준(wOBA−xwOBA 의 시프트−정상 차이) / 공통 효과 를 시프트 PA 에서 비교

    python 34_backtest_shift_defense.py

(아래는 33번 설명 — 층별 검증 공통 방법)
상황 보정층 백테스트 — 팔 각도 플래툰 / 주자 효과(스트레치·발 빠른 주자) / 병살 / 시프트 / 수비
------------------------------------------------------------
28~31번에서 선수별 상황 보정(RISP, 투수별 3회전·투구수, 구장 계수 등)은 대부분 노이즈였다.
같은 질문을 아직 검증하지 않은 층에 던진다: "이 층을 더하면 과거 데이터만으로 만든 값이 미래 경기에서 더 정확해지는가?"

방법 (31번과 같은 시간 분할)
  · 과거 = P1+P2 에서 선수별 값·기울기를 만들고, 평가는 P3 (최근 25% 경기). 기본 예측 = 앱의 현재 구성 복제
    (스플릿 0.3 + 회귀 모델 0.7, 구장 delta, 3회전 공통 ×0.5, 투구수 없음, 오늘 보정).
  · 각 층의 변형을 기본 예측에 더하고 제곱오차 차이(음수 = 더 정확)와 z 를 낸다.
  ① 암앵글: 앱의 고정 기울기 / 과거에서 새로 구한 기울기(×1, ×0.5)
  ② 주자: 투수별 스트레치 페널티(앱, 수축) / 모든 투수 공통 주자 유무 효과 / 발 빠른 주자 위협(투수별 vs 공통)
  ③ 병살: 병살 '발생' 예측력(병살은 wOBA 에 0 으로 잡혀 wOBA 정답으로는 검증 불가): 리그 평균 vs 앱 예상 병살율(땅볼율 기반 수축)
  ④ 시프트: 시즌별 시프트 비율 (2023년부터 시프트 제한 규정) + 타자별 시프트 효과의 다음 구간 재현성
  ⑤ 수비: 과거의 포지션별 수비 계수가 다음 구간 타구의 (안타 − 기대안타율)을 예측하는가 (기울기·t값)

    python 33_backtest_situational.py

주의: 병살(③)·수비(⑤)는 wOBA 가 아닌 사건(병살 발생, 타구 하나의 안타 여부)으로 검증하므로 다른 층과 점수 척도가 다릅니다.
"""
import importlib
import os
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

B = importlib.import_module("28_backtest_layers")
V = importlib.import_module("31_backtest_variants")

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
APP_CFG = dict(split_K=None, w_split=0.3, park="deltac", park_K=3000, bvp_K=500, ttop="generic", ttop_scale=0.5, pc="none", shrink=1.0)
ARM_SAME, ARM_OPP, ARM_MEAN_APP = 0.000336, -0.000320, 37.75
FAST = 28.0


def wm(x, w):
    s = w.sum()
    return float((x * w).sum() / s) if s > 0 else np.nan


def compare(rows, label, base, new, y, ok, group="", note=""):
    d = (new[ok] - y[ok]) ** 2 - (base[ok] - y[ok]) ** 2
    se = d.std() / np.sqrt(len(d))
    z = d.mean() / se if se > 0 else np.nan
    mark = "  ◀ 개선" if z < -2 else "  (악화)" if z > 2 else ""
    print(f"    {label}: 제곱오차 차이 {d.mean():+.6f} (se {se:.6f}, z {z:+.2f}){mark}{(' ' + note) if note else ''}")
    rows.append(dict(층=group, 변형=label, 차이=d.mean(), se=se, z=z))


def run():
    pitch, pa = load_pa()
    for c in ["on_1b", "on_2b", "on_3b", "outs_when_up", "hit_location", "estimated_ba_using_speedangle"] + [f"fielder_{i}" for i in range(2, 10)]:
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
    hist = pd.concat([P1, P2])
    P3 = P3.reset_index(drop=True)
    print(f"구간: 과거 P1+P2 {len(hist):,}타석 / 평가 P3 {len(P3):,}타석")
    T1 = B.build_tables(P1, pit1, spin_col)
    sc2, m2 = B.fit_model(T1, P2)
    T12 = B.build_tables(hist, pd.concat([pit1, pit2]), spin_col)
    X12 = V.extra_tables(hist, T12)
    D3 = V.Design(P3, T12, X12, sc2, m2)
    y, ok = D3.y, D3.ok
    base = D3.predict(APP_CFG)
    print(f"기본 예측(앱 현재 구성 복제): RMSE {float(np.sqrt(np.mean((base[ok] - y[ok]) ** 2))):.5f} (타석 {int(ok.sum()):,})")
    rows = []

    # ================= 수비 =================
    print("\n[1] 수비 — PA 단위: 타구 방향 비율 × 수비수 계수 합(raw)을 s 배로 더함")
    HIT = {"single", "double", "triple", "home_run"}
    bip = pa[(pa["type"] == "X") & pa["hit_location"].notna() & pa["estimated_ba_using_speedangle"].notna()].copy()
    bip["hit_location"] = bip["hit_location"].astype(int)
    bip = bip[bip["hit_location"].between(3, 9)]
    bip["resid"] = bip["events"].isin(HIT).astype(float) - bip["estimated_ba_using_speedangle"]
    bh = bip[bip["game_date"] < c2]
    # 포지션별 수비 계수: 그 위치로 간 타구에서 그 위치 수비수의 가중 평균 잔차 (가중표본 15 이상, 앱과 동일)
    fac = {}
    for loc in range(3, 10):
        sub = bh[bh["hit_location"] == loc].dropna(subset=[f"fielder_{loc}"])
        for fid, g in sub.groupby(f"fielder_{loc}"):
            wn = g["season_weight"].sum()
            if wn >= 15:
                fac[(int(fid), loc)] = wm(g["resid"], g["season_weight"])
    print(f"    수비 계수 {len(fac):,}건 (평균 {np.mean(list(fac.values())):+.4f})")
    # 타자 타구 방향 비율 (과거 타구 30개 이상, 없으면 7개 포지션 균등)
    cnt = bh.groupby(["batter", "hit_location"]).size().unstack(fill_value=0).reindex(columns=range(3, 10), fill_value=0)
    tot = cnt.sum(axis=1)
    spray = (cnt.div(tot, axis=0))[tot >= 30]
    U = np.full(7, 1 / 7)
    sp = spray.reindex(P3["batter"].values).values
    sp = np.where(np.isnan(sp), U, sp)
    raw = np.zeros(len(P3))
    for k, loc in enumerate(range(3, 10)):
        f_ = P3[f"fielder_{loc}"].values
        v = np.array([fac.get((int(a), loc), 0.0) if not np.isnan(a) else 0.0 for a in f_])
        raw += sp[:, k] * v
    print(f"    P3 raw(타구 방향 가중 수비 계수 합): 평균 {raw.mean():+.4f}, 표준편차 {raw.std():.4f}, 범위 {raw.min():+.3f}~{raw.max():+.3f}")
    r = (y - base)[ok]; x = raw[ok]
    xc = x - x.mean()
    slope = float((xc * (r - r.mean())).sum() / (xc ** 2).sum())
    se = float(np.sqrt(((r - r.mean() - slope * xc) ** 2).sum() / (len(r) - 2) / (xc ** 2).sum()))
    print(f"    (실제 wOBA − 기본 예측)을 raw 에 회귀한 최적 배율 {slope:.3f} (se {se:.3f}); 앱은 0.3")
    rows.append(dict(층="수비", 변형="최적 배율", 차이=slope, se=se))
    for s_ in (0.0, 0.3, 0.5, 0.7, 1.0):
        for cap in (0.015, 0.03, None):
            d_ = raw * s_ if cap is None else np.clip(raw * s_, -cap, cap)
            compare(rows, f"배율 {s_} 상한 {'없음' if cap is None else cap}", base, base + d_, y, ok, "수비")

    # ================= 시프트 =================
    print("\n[2] 시프트 — 시프트 PA 만 평가 (앱은 시프트가 예상될 때만 타자별 값을 더함)")
    if "if_fielding_alignment" in pa.columns:
        for df_ in (hist, P3):
            df_["shifted"] = df_["if_fielding_alignment"].astype(str).str.lower().ne("standard") & df_["if_fielding_alignment"].notna()
        valid = hist[hist["if_fielding_alignment"].notna()].copy()
        valid["gap"] = valid["woba"] - valid[TARGET]
        gen = wm(valid.loc[valid["shifted"], "gap"], valid.loc[valid["shifted"], "season_weight"]) - wm(valid.loc[~valid["shifted"], "gap"], valid.loc[~valid["shifted"], "season_weight"])
        print(f"    공통 시프트 효과(실제 wOBA − xwOBA 의 시프트−정상 차이) {gen:+.4f}")
        d_app, d_act, n_sh = {}, {}, {}
        for bid, g in valid.groupby("batter"):
            a, b = g[~g["shifted"]], g[g["shifted"]]
            if a["season_weight"].sum() < 20 or b["season_weight"].sum() < 15:
                continue
            d_app[bid] = wm(b[TARGET], b["season_weight"]) - wm(a[TARGET], a["season_weight"])
            d_act[bid] = wm(b["gap"], b["season_weight"]) - wm(a["gap"], a["season_weight"])
            n_sh[bid] = len(b)
        sh = P3["shifted"].values & P3["if_fielding_alignment"].notna().values
        okk = ok & sh
        print(f"    평가 시프트 PA {int(okk.sum()):,}개, 과거 값이 있는 타자의 PA {int((okk & P3['batter'].isin(d_app).values).sum()):,}개")
        va = P3["batter"].map(d_app).fillna(0.0).values
        vb = P3["batter"].map(d_act).fillna(0.0).values
        nn = P3["batter"].map(n_sh).fillna(0.0).values
        for s_ in (0.15, 0.3, 1.0):
            compare(rows, f"앱 방식(타자별 xwOBA 시프트−정상) ×{s_}", base, base + np.where(sh, va * s_, 0.0), y, okk, "시프트")
        for s_ in (0.15, 0.3, 1.0):
            compare(rows, f"타자별 실제 결과 기준(wOBA−xwOBA 차이) ×{s_}", base, base + np.where(sh, vb * s_, 0.0), y, okk, "시프트")
        for K in (100, 300, 1000):
            compare(rows, f"타자별 실제 결과 기준 수축 K={K}", base, base + np.where(sh, vb * nn / (nn + K), 0.0), y, okk, "시프트")
        compare(rows, "공통 시프트 효과", base, base + np.where(sh, gen, 0.0), y, okk, "시프트")
    pd.DataFrame(rows).to_csv("backtest_shift_defense.csv", index=False, encoding="utf-8-sig")
    print("\n  -> backtest_shift_defense.csv 에도 저장")


if __name__ == "__main__":
    run()
