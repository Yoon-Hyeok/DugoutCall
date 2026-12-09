"""
구장 효과 — 좌타/우타를 나누면 더 정확해지는가
------------------------------------------------------------
지금 앱: 구장별로 값 하나 = (홈 팀 타석의 실제 wOBA − xwOBA 평균 − 리그 평균) × n/(n+3000), 좌타·우타 동일 적용.
의문: 담장 거리·구조는 좌우타에 다르게 작용하는 구장이 있다(예: 양키스타디움 우측 담, 펜웨이 좌측 담).
      다만 좌우로 나누면 표본이 줄어 노이즈가 커질 수 있으므로 백테스트로 확인한다.

비교하는 방법 (전부 '구장 항'만 바꾸고 나머지 구성은 35번 최종 구성과 동일, 사후 보정 0.73/0.93 포함)
  A. 현재: 구장별 값 하나 (K=3000)
  B. 구장×좌우 분리: 구장·타석 좌우별로 따로 계산해 수축 (K 를 격자로)
  C. 계층: A 의 값 + (구장×좌우 값의 구장 평균 대비 편차를 수축한 값)  — 좌우 차이만 조심스럽게 얹는다 (K2 를 격자로)

과적합 방지: 방법·K 는 P2b(표는 P1 에서 만든 값)에서 고르고, 평가는 P3(표는 P1+P2)에서만 한다 (36번과 같은 방식).
출력: P2b 에서 고른 설정, P3 에서 A 대비 RMSE·제곱오차 차이(z), 구장별 좌우 효과 표
산출물: backtest_park_handedness.csv, park_delta_side.csv (선택된 설정으로 전체 데이터에서 계산한 구장×좌우 값 — 개선(z<-2)일 때만 앱에 반영)

    python 37_backtest_park_handedness.py
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

B = importlib.import_module("28_backtest_layers")
V = importlib.import_module("31_backtest_variants")
F = importlib.import_module("35_backtest_final")
APP_CFG = F.APP_CFG
CAL_LOW, CAL_HIGH = 0.73, 0.93
K_A = 3000
K_GRID_B = [1500, 3000, 6000, 12000]
K_GRID_C = [2000, 4000, 8000, 16000]


def gap_tables(hist):
    """과거 타석(hist)에서 구장별·구장×좌우별 (실제 wOBA − xwOBA) 평균과 표본 수"""
    hm = hist[hist["bat_home"] == 1].copy()
    hm["gap"] = hm["woba"] - hm[TARGET]
    t = hm.groupby("home_team").agg(gap=("gap", "mean"), n=("gap", "size"))
    ts = hm.groupby(["home_team", "stand"]).agg(gap=("gap", "mean"), n=("gap", "size"))
    mean_all = float((t["gap"] * t["n"]).sum() / t["n"].sum())
    mean_side = {s: float((g["gap"] * g["n"]).sum() / g["n"].sum()) for s, g in ts.reset_index().groupby("stand")}
    return t, ts, mean_all, mean_side


def park_terms(frame, hist, kB=None, kC=None):
    """frame(평가 타석)의 구장 항 세 가지: A, B(kB), C(kC). 값은 xwOBA 에 더하는 양"""
    t, ts, mean_all, mean_side = gap_tables(hist)
    home = frame["home_team"].values
    stand = frame["stand"].astype(object).values
    gA = pd.Series(home).map(t["gap"]).fillna(mean_all).values
    nA = pd.Series(home).map(t["n"]).fillna(0.0).values
    dA = (gA - mean_all) * nA / (nA + K_A)
    idx = pd.MultiIndex.from_arrays([home, stand])
    sub = ts.reindex(idx)
    gS = sub["gap"].values
    nS = np.nan_to_num(sub["n"].values)
    mS = np.array([mean_side.get(s, mean_all) for s in stand])
    gS = np.where(np.isnan(gS), mS, gS)
    out = {"A": dA}
    if kB is not None:
        out["B"] = (gS - mS) * nS / (nS + kB)
    if kC is not None:
        dev = (gS - mS) - (gA - mean_all)          # 구장 평균 대비 이 좌우의 편차
        out["C"] = dA + dev * nS / (nS + kC)
    return out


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
    print(f"방법·K 를 고르는 구간 P2b {len(P2b):,}타석 / 평가 P3 {len(P3):,}타석")
    nopark = dict(APP_CFG, park="none")

    # ---- P2b: 표 P1, 회귀 P2a ----
    T1 = B.build_tables(P1, pit1, spin_col)
    sc1, m1 = B.fit_model(T1, P2a)
    X1 = V.extra_tables(P1, T1)
    D2 = V.Design(P2b, T1, X1, sc1, m1)
    L2_ = F.compute_layers(P2b, P1r, pa, c1)
    base2 = D2.predict(nopark) + L2_["arm"] + L2_["runner_new"] + L2_["shift_new"]
    ok2, y2, lg2 = D2.ok, D2.y, D2.lg
    # ---- P3: 표 P1+P2, 회귀 P2 ----
    sc2, m2 = B.fit_model(T1, P2)
    T12 = B.build_tables(hist, pd.concat([pit1, pit2]), spin_col)
    X12 = V.extra_tables(hist, T12)
    D3 = V.Design(P3, T12, X12, sc2, m2)
    L3_ = F.compute_layers(P3, hist, pa, c2)
    base3 = D3.predict(nopark) + L3_["arm"] + L3_["runner_new"] + L3_["shift_new"]
    ok3, y3, lg3 = D3.ok, D3.y, D3.lg

    def cal(p, lg):
        return lg + np.where(p < lg, CAL_LOW, CAL_HIGH) * (p - lg)

    def mse(p, y, ok):
        return float(np.mean((p[ok] - y[ok]) ** 2))

    # 후보 설정 (P2b)
    cands = [("A 현재(구장별 하나)", None, None, "A")]
    cands += [(f"B 구장×좌우 K={kb}", kb, None, "B") for kb in K_GRID_B]
    cands += [(f"C 계층 K2={kc}", None, kc, "C") for kc in K_GRID_C]
    t2 = {}
    for name, kb, kc, key in cands:
        terms = park_terms(P2b, P1r, kb, kc)
        t2[name] = mse(cal(base2 + terms[key], lg2), y2, ok2)
    print("\n[P2b] 설정별 MSE (낮을수록 좋음, 사후 보정 포함)")
    for name, v in t2.items():
        print(f"  {name}: {v:.6f}")
    best = min(t2, key=t2.get)
    bname, bkb, bkc, bkey = next(c for c in cands if c[0] == best)
    print(f"\nP2b 에서 고른 설정: {best}")

    # ---- P3 평가 ----
    tA = park_terms(P3, hist, None, None)["A"]
    pA = cal(base3 + tA, lg3)
    terms3 = park_terms(P3, hist, bkb, bkc)
    pX = cal(base3 + terms3[bkey], lg3)
    rmA, slA, _ = B.metrics(pA[ok3], y3[ok3])
    rmX, slX, _ = B.metrics(pX[ok3], y3[ok3])
    d, se, z = V.z_vs(pA, pX, y3, ok3)
    print(f"\n[P3 평가] 현재 방식(A): RMSE {rmA:.5f} 기울기 {slA:.3f} / 선택 설정({bname}): RMSE {rmX:.5f} 기울기 {slX:.3f}")
    print(f"  A 대비 제곱오차 차이 {d:+.6f} (se {se:.6f}, z {z:+.2f}; 음수·|z|>2 = 좌우 분리가 더 정확)")
    rows = [dict(설정="A 현재", P3_rmse=rmA, 차이=0.0, se=0.0, z=np.nan), dict(설정=bname, P3_rmse=rmX, 차이=d, se=se, z=z)]
    # 참고: P3 에서 모든 설정을 평가 (선택에 쓰이지 않은 값 — 설정 민감도 확인용)
    print("\n[참고] P3 에서 모든 설정 (선택 근거 아님)")
    for name, kb, kc, key in cands:
        tt = park_terms(P3, hist, kb, kc)[key]
        p = cal(base3 + tt, lg3)
        dd, ss, zz = V.z_vs(pA, p, y3, ok3)
        print(f"  {name}: RMSE {B.metrics(p[ok3], y3[ok3])[0]:.5f} · A 대비 {dd:+.6f} (z {zz:+.2f})")
        rows.append(dict(설정="[참고] " + name, P3_rmse=B.metrics(p[ok3], y3[ok3])[0], 차이=dd, se=ss, z=zz))
    pd.DataFrame(rows).to_csv("backtest_park_handedness.csv", index=False, encoding="utf-8-sig")

    # ---- 전체 데이터로 구장×좌우 값 계산 (선택 설정) ----
    t, ts, mean_all, mean_side = gap_tables(pa)
    recs = []
    for (team, side), r in ts.iterrows():
        gA_ = t.loc[team, "gap"]; nA_ = t.loc[team, "n"]
        dA_ = (gA_ - mean_all) * nA_ / (nA_ + K_A)
        mS_ = mean_side.get(side, mean_all)
        if bkey == "B":
            dv = (r["gap"] - mS_) * r["n"] / (r["n"] + bkb)
        elif bkey == "C":
            dv = dA_ + ((r["gap"] - mS_) - (gA_ - mean_all)) * r["n"] / (r["n"] + bkc)
        else:
            dv = dA_
        recs.append(dict(team=team, side=side, delta=dv, delta_all=dA_, n=int(r["n"])))
    out = pd.DataFrame(recs)
    wide = out.pivot(index="team", columns="side", values="delta")
    wide["차이(L−R)"] = wide.get("L", np.nan) - wide.get("R", np.nan)
    print("\n[구장별 좌우 효과 — 선택 설정, 전체 데이터] delta (양수 = 타자 친화)")
    print(wide.sort_values("차이(L−R)", ascending=False).round(4).to_string())
    out.round(5).to_csv("park_delta_side.csv", index=False)
    print("\n저장됨: backtest_park_handedness.csv, park_delta_side.csv")


if __name__ == "__main__":
    run()
