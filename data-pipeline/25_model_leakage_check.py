"""
모델 누수 점검 + 보정(캘리브레이션) 검증
------------------------------------------------------------
05번 학습은 선수 지표(타구속도, 구종·존별 xwOBA 등)를 "전체 기간" 데이터로 만든 뒤 같은 타석들로 학습·검증합니다.
이 경우 지표 안에 정답(그 타석의 결과)이 섞여 있어 계수와 성능이 과대평가될 수 있습니다.
특히 타자-구종/존 상성은 그 타자 자신의 결과로 만든 값이라 위험합니다.

방법 (시간순 3구간: P1 앞 50% / P2 다음 25% / P3 마지막 25%)
  A) 누수 있음 (기존 방식): 지표를 전체 기간으로 계산 → P2로 학습 → P3 평가
  B) 평가만 깨끗:         지표를 P1+P2로 계산     → P2로 학습 → P3 평가  (학습 누수는 남음)
  C) 완전히 깨끗:         지표를 P1로 계산        → P2로 학습 → P3 평가  (학습·평가 모두 누수 없음)
  D) C에서 타자-구종/존 상성 2개를 뺀 모델
평가 지표: RMSE, 상관, 보정 기울기(실제 ~ 예측 회귀의 기울기; 1이면 정확, 1보다 작으면 모델이 과신)
출력: 방식별 비교표, 계수 비교표, 보정 구간표(C), 그리고 계수를 얼마나 줄일지 권장 배율

    python 25_model_leakage_check.py [--no-write]
입력: statcast_raw_*.parquet (05번과 같은 입력)       산출물: model_leakage_check.csv (참고용, 앱 데이터엔 영향 없음)
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

TARGET = "estimated_woba_using_speedangle"
FEATURES = ["b_ev", "b_vs_arsenal", "b_vs_zone",
            "p_velo", "p_ext", "p_evallowed", "p_hardhitallowed", "platoon"]
NO_MATCHUP = [f for f in FEATURES if f not in ("b_vs_arsenal", "b_vs_zone")]
MIN_PT_W, MIN_ZONE_W = 15, 20     # 05번과 같은 기준


def wmean(src, key, col):
    """key 별 col 의 가중 평균 (결측은 제외)"""
    x = src[col]
    ok = x.notna()
    w = src["season_weight"].where(ok, 0.0)
    num = (x.fillna(0.0) * w).groupby(src[key]).sum()
    den = w.groupby(src[key]).sum()
    return (num / den.replace(0, np.nan))


def profiles(src, spin_col):
    """src(투구 단위, 타겟이 있는 행)로 선수 프로필·구종/존 행렬 계산"""
    s = src.copy()
    s["hh"] = (s["launch_speed"] >= 95).astype(float)
    s["whiff"] = (s["description"] == "swinging_strike").astype(float)
    league = np.average(s[TARGET], weights=s["season_weight"])
    b = pd.DataFrame({"b_ev": wmean(s, "batter", "launch_speed"), "b_hardhit": wmean(s, "batter", "hh"),
                      "b_whiff": wmean(s, "batter", "whiff"), "b_overall": wmean(s, "batter", TARGET)})
    p = pd.DataFrame({"p_velo": wmean(s, "pitcher", "release_speed"), "p_spin": wmean(s, "pitcher", spin_col),
                      "p_ext": wmean(s, "pitcher", "release_extension"), "p_evallowed": wmean(s, "pitcher", "launch_speed"),
                      "p_hardhitallowed": wmean(s, "pitcher", "hh")})

    def matrix(cat):
        d = s.dropna(subset=[cat])
        thr = MIN_PT_W if cat == "pitch_type" else MIN_ZONE_W
        g = d.assign(wx=d[TARGET] * d["season_weight"]).groupby(["batter", cat]).agg(w=("season_weight", "sum"), wx=("wx", "sum"))
        g["x"] = np.where(g["w"] >= thr, g["wx"] / g["w"], np.nan)
        bm = g["x"].unstack(cat)
        bm = bm.apply(lambda col: col.fillna(b["b_overall"])).fillna(league)         # 표본 부족 → 그 타자 전체 xwOBA → 리그 평균
        pc = d.groupby(["pitcher", cat])["season_weight"].sum().unstack(cat).fillna(0.0)
        pc = pc.div(pc.sum(axis=1), axis=0)
        cols = sorted(set(bm.columns) | set(pc.columns))
        return bm.reindex(columns=cols).fillna(league), pc.reindex(columns=cols).fillna(0.0)
    return b, p, matrix("pitch_type"), matrix("zone"), league


def features_of(pa, prof):
    b, p, (b_pt, p_pt), (b_z, p_z), _ = prof
    X = pd.DataFrame(index=pa.index)
    for c in ("b_ev", "b_hardhit", "b_whiff"):
        X[c] = pa["batter"].map(b[c])
    for c in ("p_velo", "p_spin", "p_ext", "p_evallowed", "p_hardhitallowed"):
        X[c] = pa["pitcher"].map(p[c])

    def dot(bm, pm):
        bi = bm.reindex(pa["batter"].values).values
        pi = pm.reindex(pa["pitcher"].values).values
        return (bi * pi).sum(axis=1) * np.where(np.isnan(bi).any(axis=1) | np.isnan(pi).any(axis=1), np.nan, 1.0)
    X["b_vs_arsenal"] = dot(b_pt, p_pt)
    X["b_vs_zone"] = dot(b_z, p_z)
    X["platoon"] = (pa["stand"] == pa["p_throws"]).astype(int)
    return X[FEATURES]


def fit(X, y, w):
    sc = StandardScaler().fit(X.values)
    m = RidgeCV(alphas=np.logspace(-3, 3, 20)).fit(sc.transform(X.values), y, sample_weight=w)
    return sc, m


def evaluate(sc, m, X, y, w):
    pred = m.predict(sc.transform(X.values))
    err = pred - y
    rmse = float(np.sqrt(np.average(err ** 2, weights=w)))
    corr = float(np.corrcoef(pred, y)[0, 1])
    pm, ym = np.average(pred, weights=w), np.average(y, weights=w)
    slope = float(np.sum(w * (pred - pm) * (y - ym)) / np.sum(w * (pred - pm) ** 2))   # 실제 ~ 예측 기울기
    return {"rmse": rmse, "corr": corr, "slope": slope, "pred": pred}


def leak_free_fit(df, pa, spin_col, features=FEATURES, profile_frac=0.5, verbose=True):
    """05번 학습에서 사용: 선수 지표는 앞 구간(profile_frac)으로만 만들고, 계수는 그 이후 구간의 타석으로 학습.
    → 정답이 지표에 섞이는 누수가 없어, 실제 예측(과거 지표 → 미래 경기)과 같은 조건에서 계수가 정해진다.
    반환: (scaler, ridge, report)  — report 는 뒤 구간을 시간순 2/3 학습 / 1/3 평가한 성능(RMSE·상관·보정 기울기)"""
    dates = np.sort(pd.to_datetime(pa["game_date"]).unique())
    cut = dates[int(len(dates) * profile_frac)]
    src_early = df[pd.to_datetime(df["game_date"]) < cut]
    prof = profiles(src_early, spin_col)
    late = pa[pd.to_datetime(pa["game_date"]) >= cut]
    X = features_of(late, prof)[features]
    ok = X.notna().all(axis=1).values
    X, late = X[ok], late[ok]
    y, w = late[TARGET].values, late["season_weight"].values
    order = np.argsort(pd.to_datetime(late["game_date"]).values, kind="stable")
    k = int(len(order) * 2 / 3)
    tr, te = order[:k], order[k:]
    sc_v, m_v = fit(X.iloc[tr], y[tr], w[tr])
    r = evaluate(sc_v, m_v, X.iloc[te], y[te], w[te])
    report = {k_: v for k_, v in r.items() if k_ != "pred"}
    if verbose:
        print(f"[누수 없는 학습] 지표 구간 ~{pd.Timestamp(cut).date()} / 학습 타석 {len(X):,} (검증용 분할: 학습 {len(tr):,} → 평가 {len(te):,})")
        print(f"  평가: RMSE {r['rmse']:.5f} · 상관 {r['corr']:.4f} · 보정 기울기 {r['slope']:.3f}  (1에 가까울수록 정확, 1 미만이면 과신)")
    sc, m = fit(X, y, w)
    return sc, m, report


def run(df, spin_col, write=True):
    df = df.dropna(subset=[TARGET]).copy()
    df["game_date"] = pd.to_datetime(df["game_date"])
    pa = df.sort_values("pitch_number").groupby(["game_pk", "at_bat_number"]).tail(1).copy()
    dates = np.sort(pa["game_date"].unique())
    c1, c2 = dates[int(len(dates) * 0.50)], dates[int(len(dates) * 0.75)]
    in1, in2, in3 = (lambda d: d < c1), (lambda d: (d >= c1) & (d < c2)), (lambda d: d >= c2)
    P2, P3 = pa[in2(pa["game_date"])], pa[in3(pa["game_date"])]
    print(f"구간: P1 ~{pd.Timestamp(c1).date()} / P2 ~{pd.Timestamp(c2).date()} / P3 이후  |  타석 P2 {len(P2):,} · P3 {len(P3):,}")

    src_all = df
    src_p1 = df[in1(df["game_date"])]
    src_p12 = df[~in3(df["game_date"])]
    results, coefs, cal = {}, {}, None
    base = np.average(P3[TARGET], weights=P3["season_weight"])
    base_rmse = float(np.sqrt(np.average((P3[TARGET] - base) ** 2, weights=P3["season_weight"])))
    for name, src, feats in (("A 누수 있음(기존)", src_all, FEATURES), ("B 평가만 깨끗", src_p12, FEATURES),
                             ("C 완전히 깨끗", src_p1, FEATURES), ("D C에서 상성 제외", src_p1, NO_MATCHUP)):
        prof = profiles(src, spin_col)
        X2, X3 = features_of(P2, prof)[feats], features_of(P3, prof)[feats]
        k2, k3 = X2.notna().all(axis=1).values, X3.notna().all(axis=1).values
        sc, m = fit(X2[k2], P2[TARGET].values[k2], P2["season_weight"].values[k2])
        r = evaluate(sc, m, X3[k3], P3[TARGET].values[k3], P3["season_weight"].values[k3])
        results[name] = {**{k: v for k, v in r.items() if k != "pred"}, "n_test": int(k3.sum()), "n_feat": len(feats)}
        coefs[name] = dict(zip(feats, m.coef_))
        if name.startswith("C"):
            cal = pd.DataFrame({"pred": r["pred"], "y": P3[TARGET].values[k3], "w": P3["season_weight"].values[k3]})
    print(f"\n[평가: P3] 평균만 쓰는 기준선 RMSE {base_rmse:.5f}")
    print(f"{'방식':22s} {'입력':>4s} {'RMSE':>9s} {'상관':>7s} {'보정기울기':>9s}")
    for k, v in results.items():
        print(f"{k:22s} {v['n_feat']:>4d} {v['rmse']:>9.5f} {v['corr']:>7.4f} {v['slope']:>9.3f}")
    cdf = pd.DataFrame(coefs).reindex(FEATURES)
    print("\n[회귀 계수 비교] (표준화 입력 기준)")
    print(cdf.round(5).to_string())
    cal["bin"] = pd.qcut(cal["pred"], 10, labels=False, duplicates="drop")
    ct = cal.groupby("bin").apply(lambda g: pd.Series({"예측": np.average(g.pred, weights=g.w), "실제": np.average(g.y, weights=g.w), "타석": len(g)}))
    print("\n[보정 구간표 — C방식, 예측 낮은 구간 → 높은 구간]")
    print(ct.round(4).to_string())
    sC = results["C 완전히 깨끗"]["slope"]
    print("\n[판정]")
    print(f"  보정 기울기(C) = {sC:.2f}  →  " + ("예측 차이가 실제와 잘 맞음" if sC >= 0.9 else
          f"모델이 과신: 예측값의 (평균 대비) 차이를 약 {sC:.2f}배로 줄이는 것을 권장" if sC > 0 else "예측이 실제와 무관 — 모델 재검토"))
    ratio = {f: cdf.loc[f, "C 완전히 깨끗"] / cdf.loc[f, "A 누수 있음(기존)"] for f in ("b_vs_arsenal", "b_vs_zone") if cdf.loc[f, "A 누수 있음(기존)"]}
    for f, r in ratio.items():
        print(f"  {f}: 깨끗한 계수 / 기존 계수 = {r:.2f}" + ("  (깨끗한 데이터에서는 효과가 사라지거나 반대 → 누수 의심)" if r <= 0 else "  (누수로 부풀려졌음)" if r < 0.7 else ""))
    dm = results["C 완전히 깨끗"]["rmse"] - results["D C에서 상성 제외"]["rmse"]
    print(f"  상성 2개의 순수 기여(C RMSE − D RMSE) = {dm:+.5f}  " + "(음수면 상성이 실제로 도움)")
    if write:
        out = pd.DataFrame(results).T; out.index.name = "scenario"; out.to_csv("model_leakage_check.csv")
        cdf.to_csv("model_leakage_coefs.csv"); print("저장됨: model_leakage_check.csv, model_leakage_coefs.csv")
    return results, cdf


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--no-write", action="store_true"); a = ap.parse_args()
    from season_weighting import load_combined_statcast
    d = load_combined_statcast()
    spin = "release_spin_rate" if "release_spin_rate" in d.columns else "release_spin"
    run(d, spin, write=not a.no_write)
