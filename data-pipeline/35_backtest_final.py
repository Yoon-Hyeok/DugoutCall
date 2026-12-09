"""
최종 구성 점검 — 28~34번 백테스트로 확정한 구성을 한데 합쳐 P3(최근 25% 경기)에서 처음 구성과 비교
------------------------------------------------------------
비교하는 구성 (모두 과거 P1+P2 의 표·선수값만 사용, 평가는 P3 의 실제 wOBA)
  · 리그 평균 / L2 회귀 모델만
  · 처음 구성(복제): 스플릿 0.5 + 모델 0.5, 구장 계수+선수별 홈/원정, 투수별 3회전·투구수, 오늘 보정,
                      + 암앵글(앱 고정 기울기) + 투수별 스트레치·발 빠른 주자 위협 + 수비(타구 방향 가중 ×0.3, 상한 ±0.015) + 시프트(원값, 시프트 PA)
                      (병살은 wOBA 로 검증할 수 없어 양쪽 모두 제외)
  · 최종 구성(보정 전): 스플릿 0.3 + 모델 0.7, 구장 delta(리그 평균 제외, K=3000), 상대전적 K=500, 3회전 공통 ×0.5, 투구수 없음, 오늘 보정,
                      + 암앵글(앱 고정 기울기) + 공통 주자 효과(과거에서 구함) + 시프트 ×0.15(시프트 PA)

  · 최종 구성(보정 포함): 위 최종 구성에 앱의 예측 편차 보정(평균 아래 ×0.73 / 위 ×0.93, 36번)을 더함 = 지금 앱과 같은 구성
출력: RMSE · 보정 기울기 · 상관 · 최종 vs 처음 구성의 제곱오차 차이(z), 예측 10분위별 실제 wOBA(보정표)

    python 35_backtest_final.py
산출물: backtest_final.csv, backtest_final_deciles.csv
주의: 암앵글 기울기는 앱의 고정값이라 전체 데이터에서 구한 값(P3 포함)이므로 약간 낙관적입니다.
      시프트는 '시프트로 분류된 PA 에서만' 더합니다(앱에서 사용자가 시프트 예상을 켠 경우).
"""
import importlib
import os
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

B = importlib.import_module("28_backtest_layers")
V = importlib.import_module("31_backtest_variants")
S33 = importlib.import_module("33_backtest_situational")
wm, APP_CFG = S33.wm, S33.APP_CFG
DATA = S33.DATA


def compute_layers(P3, hist, pa, cut):
    """평가 구간 P3 의 타석별 층 값. hist = 그 이전 과거 타석, cut = 과거/평가 경계 날짜"""
    n = len(P3)
    # 암앵글 (앱 고정 기울기, 평균 37.75°)
    arm_term = np.zeros(n)
    if "arm_angle" in hist.columns and hist["arm_angle"].notna().any():
        h = hist[hist["arm_angle"].notna()]
        parm = (h["arm_angle"] * h["season_weight"]).groupby(h["pitcher"]).sum() / h["season_weight"].groupby(h["pitcher"]).sum()
        a3 = P3["pitcher"].map(parm).values.astype(float)
        opp = P3["stand"].values != P3["p_throws"].values
        sl = np.where(opp, S33.ARM_OPP, S33.ARM_SAME)
        arm_term = np.where(np.isnan(a3), 0.0, sl * (a3 - S33.ARM_MEAN_APP))
    # 주자
    for df_ in (hist, P3):
        for c in ("on_1b", "on_2b", "on_3b"):
            df_[c] = pd.to_numeric(df_[c], errors="coerce")
    on_h = (hist["on_1b"].notna() | hist["on_2b"].notna() | hist["on_3b"].notna()).values
    on_3 = (P3["on_1b"].notna() | P3["on_2b"].notna() | P3["on_3b"].notna()).values
    hg = hist.copy(); hg["on"] = on_h
    gap = hg["woba"] - hg[TARGET]
    gap_all = wm(gap, hg["season_weight"])
    g_on = wm(gap[hg["on"]], hg.loc[hg["on"], "season_weight"]) - gap_all
    g_off = wm(gap[~hg["on"]], hg.loc[~hg["on"], "season_weight"]) - gap_all
    runner_new = np.where(on_3, g_on, g_off)
    print(f"공통 주자 상태 효과: 주자 있음 {g_on:+.4f} / 없음 {g_off:+.4f} (앱 +0.0072 / −0.0054)")
    # 처음 구성의 투수별 스트레치·위협
    st = {}
    for pid, g in hg.groupby("pitcher"):
        a, b = g[g["on"]], g[~g["on"]]
        if a["season_weight"].sum() >= 20 and b["season_weight"].sum() >= 20:
            st[pid] = wm(a[TARGET], a["season_weight"]) - wm(b[TARGET], b["season_weight"])
    stp = P3["pitcher"].map(st).values.astype(float)
    runner_old = np.where(on_3 & ~np.isnan(stp), stp, 0.0)
    spd = {}
    p_ = os.path.join(DATA, "sprint_speed.csv")
    if os.path.exists(p_):
        t = pd.read_csv(p_); spd = dict(zip(t["mlbam_id"].astype(int), t["sprint_speed"].astype(float)))
    if spd:
        def fast(d):
            f1 = d["on_1b"].map(lambda v: spd.get(int(v), 0) >= S33.FAST if pd.notna(v) else False)
            f2 = d["on_2b"].map(lambda v: spd.get(int(v), 0) >= S33.FAST if pd.notna(v) else False)
            return (f1 | f2).values
        hg["fast"] = fast(hist); f3 = fast(P3)
        th = {}
        for pid, g in hg[hg["on"]].groupby("pitcher"):
            f_ = g[g["fast"]]
            if f_["season_weight"].sum() >= 15:
                th[pid] = wm(f_[TARGET], f_["season_weight"]) - wm(g[TARGET], g["season_weight"])
        thp = P3["pitcher"].map(th).values.astype(float)
        runner_old = runner_old + np.where(f3 & ~np.isnan(thp), thp, 0.0)
    # 시프트
    shift_old = np.zeros(n); shift_new = np.zeros(n)
    if "if_fielding_alignment" in pa.columns:
        for df_ in (hist, P3):
            df_["shifted"] = df_["if_fielding_alignment"].notna() & df_["if_fielding_alignment"].astype(str).str.lower().ne("standard")
        valid = hist[hist["if_fielding_alignment"].notna()]
        dl = {}
        for bid, g in valid.groupby("batter"):
            a, b = g[~g["shifted"]], g[g["shifted"]]
            if a["season_weight"].sum() >= 20 and b["season_weight"].sum() >= 15:
                dl[bid] = wm(b[TARGET], b["season_weight"]) - wm(a[TARGET], a["season_weight"])
        v = P3["batter"].map(dl).fillna(0.0).values
        sh = P3["shifted"].values
        shift_old = np.where(sh, v, 0.0); shift_new = np.where(sh, v * 0.15, 0.0)
    # 수비 (처음 구성)
    def_old = np.zeros(n)
    if all(c in pa.columns for c in ("type", "hit_location", "estimated_ba_using_speedangle")):
        HIT = {"single", "double", "triple", "home_run"}
        bip = pa[(pa["type"] == "X") & pa["hit_location"].notna() & pa["estimated_ba_using_speedangle"].notna()].copy()
        bip["hit_location"] = bip["hit_location"].astype(int)
        bip = bip[bip["hit_location"].between(3, 9)]
        bip["resid"] = bip["events"].isin(HIT).astype(float) - bip["estimated_ba_using_speedangle"]
        bh = bip[bip["game_date"] < cut]
        fac = {}
        for loc in range(3, 10):
            sub = bh[bh["hit_location"] == loc].dropna(subset=[f"fielder_{loc}"])
            for fid, g in sub.groupby(f"fielder_{loc}"):
                if g["season_weight"].sum() >= 15:
                    fac[(int(fid), loc)] = wm(g["resid"], g["season_weight"])
        cnt = bh.groupby(["batter", "hit_location"]).size().unstack(fill_value=0).reindex(columns=range(3, 10), fill_value=0)
        tot = cnt.sum(axis=1)
        spray = (cnt.div(tot, axis=0))[tot >= 30]
        spv = spray.reindex(P3["batter"].values).values
        spv = np.where(np.isnan(spv), 1 / 7, spv)
        raw = np.zeros(n)
        for k, loc in enumerate(range(3, 10)):
            f_ = P3[f"fielder_{loc}"].values
            raw += spv[:, k] * np.array([fac.get((int(a), loc), 0.0) if not np.isnan(a) else 0.0 for a in f_])
        def_old = np.clip(raw * 0.3, -0.015, 0.015)

    return dict(arm=arm_term, runner_new=runner_new, runner_old=runner_old, shift_old=shift_old, shift_new=shift_new, def_old=def_old,
                g_on=g_on, g_off=g_off)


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
    hist = pd.concat([P1, P2]).reset_index(drop=True)
    P3 = P3.reset_index(drop=True)
    print(f"구간: 과거 P1+P2 {len(hist):,}타석 / 평가 P3 {len(P3):,}타석 (~{pd.Timestamp(c2).date()} 이후)")
    T1 = B.build_tables(P1, pit1, spin_col)
    sc2, m2 = B.fit_model(T1, P2)
    T12 = B.build_tables(hist, pd.concat([pit1, pit2]), spin_col)
    X12 = V.extra_tables(hist, T12)
    D = V.Design(P3, T12, X12, sc2, m2)
    y, ok, lg = D.y, D.ok, D.lg
    n = len(P3)

    n = len(P3)
    Ly = compute_layers(P3, hist, pa, c2)
    arm_term, runner_new, runner_old = Ly['arm'], Ly['runner_new'], Ly['runner_old']
    shift_old, shift_new, def_old = Ly['shift_old'], Ly['shift_new'], Ly['def_old']

    # ---------- 구성별 예측 ----------
    old = D.predict(dict()) + arm_term + runner_old + def_old + shift_old
    new = D.predict(APP_CFG) + arm_term + runner_new + shift_new
    l2 = np.where(np.isnan(D.model), lg, D.model)
    new_cal = lg + np.where(new < lg, 0.73, 0.93) * (new - lg)
    cfgs = (("리그 평균", np.full(n, lg)), ("L2 회귀 모델만", l2), ("처음 구성(복제)", old), ("최종 구성(보정 전)", new), ("최종 구성(보정 포함, 현재 앱)", new_cal))
    print(f"\n[최종 P3] 타석 {int(ok.sum()):,}")
    out = []
    for name, p in cfgs:
        rm, sl_, co = B.metrics(p[ok], y[ok])
        print(f"  {name}: RMSE {rm:.5f} · 보정 기울기 {sl_:.3f} · 상관 {co:.4f}")
        out.append(dict(구성=name, rmse=rm, slope=sl_, corr=co))
    for lab, ref in (("처음 구성(복제)", old), ("L2 회귀 모델만", l2), ("리그 평균", np.full(n, lg)), ("최종 구성(보정 전)", new)):
        d, se, z = V.z_vs(ref, new_cal, y, ok)
        print(f"  최종(보정 포함) vs {lab}: 제곱오차 차이 {d:+.6f} (se {se:.6f}, z {z:+.2f}; 음수·|z|>2 = 최종 구성이 더 정확)")
        out.append(dict(구성=f"최종(보정 포함) vs {lab}", diff=d, se=se, z=z))
    pd.DataFrame(out).to_csv("backtest_final.csv", index=False, encoding="utf-8-sig")

    # 보정표: 최종 구성 예측 10분위별 평균 예측 vs 실제 wOBA
    df_ = pd.DataFrame({"pred": new_cal[ok], "y": y[ok]})
    df_["dec"] = pd.qcut(df_["pred"].rank(method="first"), 10, labels=range(1, 11))
    t = df_.groupby("dec", observed=True).agg(평균예측=("pred", "mean"), 실제wOBA=("y", "mean"), 타석=("y", "size"))
    se = df_.groupby("dec", observed=True)["y"].std() / np.sqrt(t["타석"])
    t["실제se"] = se
    print("\n[보정표] 최종 구성(보정 포함) 예측 10분위별 평균 예측과 실제 wOBA (평균 예측 ≈ 실제 이면 잘 맞는 것)")
    print(t.to_string(float_format=lambda v: f"{v:.4f}" if v < 10 else f"{v:,.0f}"))
    t.to_csv("backtest_final_deciles.csv", encoding="utf-8-sig")
    print("\n  -> backtest_final.csv, backtest_final_deciles.csv 에도 저장")


if __name__ == "__main__":
    run()
