"""
앱 보정 층별 백테스트 — 실제 타석 결과(wOBA)와 비교
------------------------------------------------------------
질문: 앱이 쌓는 보정 층(스플릿 → 회귀 모델 → 구장 → 3회전·투구수 → 오늘 타격감·투구 내용)이
      실제 타석 결과를 더 잘 맞히게 만드는가? 그리고 임의로 정한 상수(K, 상한, 수축 계수)는 데이터로 어떻게 보이는가?

설계 (모두 '과거 → 미래' 방향, 누수 없음. 시간 구간은 25번과 같은 P1 50% / P2 25% / P3 25%)
  · 튜닝: 선수 지표·표는 P1로 만들고, 회귀 계수는 P2 앞 2/3로 학습, 상수 튜닝·평가는 P2 뒤 1/3
  · 최종 평가: 선수 지표·표를 P1+P2로 만들고(앱 실사용 조건에 가까움), 회귀 계수는 P2 전체로 학습, P3에서 평가
  · 정답: 타석의 실제 wOBA(woba_value, woba_denom==1 인 타석)
  · 같은 타석 집합(회귀 모델 값이 있는 타석)에서 층마다 RMSE를 비교하고, 직전 층 대비 제곱오차 차이의 표준오차(z)도 함께 출력

앱과의 차이 (단순화 — 방향 확인용, 앱 값과 똑같지는 않음)
  · 구장: 구장 계수(홈 타석 xwOBA ÷ 리그, 표본 수축) + 타자·투수의 홈/원정 차이 0.3 반영. 선수별 구장 기록(0.5 가중)은 미반영
  · 투구수: 보직별 구간 대신 15구 단위 구간, 그 투수의 '신선(0~14구)' 대비 차이(표본 30타석 이상)
  · 상대전적(BvP), 병살, 시프트, 수비, 주자 보정, 암앵글은 미반영 (타석 단위로 복원 불가하거나 층 효과가 작음)

    python 28_backtest_layers.py
입력: statcast_raw_*.parquet     산출물: backtest_layers.csv, backtest_today_form.csv (참고용, 앱 데이터에는 영향 없음)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

lk = importlib.import_module("25_model_leakage_check")
FEATURES = lk.FEATURES

MIN_SPLIT_W = 20          # 백테스트용 단순화: 스플릿 최소 가중 표본 (앱은 컷오프 없이 pa/(pa+150) 수축, 44번 참고)
TTOP_MIN_W = 20           # 05번 3회전 페널티 최소 표본
PC_BUCKET = 15            # 투구수 구간 폭
PC_MIN_PA = 30
PARK_N_SHRINK = 3000
HOME_AWAY_MIN = 50
# 앱 현재 설정
APP = dict(ttop_shrink=1.0, pc_shrink=0.3, pc_cap=0.025,
           b_K=12, b_cap=0.015, s_K=40, s_cap=0.02, r_K=20, r_cap=0.01)


def wmean(x, w):
    ok = x.notna()
    return float((x[ok] * w[ok]).sum() / w[ok].sum()) if w[ok].sum() > 0 else np.nan


def grp_wmean(src, keys, col="est", wcol="season_weight", min_w=0):
    t = src.assign(_x=src[col] * src[wcol])
    g = t.groupby(keys).agg(x=("_x", "sum"), w=(wcol, "sum"), n=(col, "size"))
    g["v"] = np.where(g["w"] >= min_w, g["x"] / g["w"], np.nan)
    return g


def build_tables(src_pa, src_pitch, spin_col):
    """선수 지표·보정 표를 src(과거 기간)로 만든다"""
    s = src_pa.copy()
    s["est"] = s[TARGET]
    lg = wmean(s["est"], s["season_weight"])
    T = {"lg": lg}
    T["bh"] = grp_wmean(s, ["batter", "p_throws"], min_w=MIN_SPLIT_W)["v"]
    T["ps"] = grp_wmean(s, ["pitcher", "stand"], min_w=MIN_SPLIT_W)["v"]
    # 구장
    home = s[s["bat_home"] == 1]
    gp = grp_wmean(home, ["home_team"])
    pf_raw = gp["v"] / lg
    T["pf"] = 1 + (pf_raw - 1) * gp["n"] / (gp["n"] + PARK_N_SHRINK)
    bo = grp_wmean(s, ["batter"])["v"]
    bha = grp_wmean(s, ["batter", "bat_home"]); T["b_ha"] = bha["v"].where(bha["n"] >= HOME_AWAY_MIN); T["b_all"] = bo
    s["p_home"] = 1 - s["bat_home"]
    pha = grp_wmean(s, ["pitcher", "p_home"]); T["p_ha"] = pha["v"].where(pha["n"] >= HOME_AWAY_MIN)
    # 3회전 페널티
    t1, t3 = s[s["face_n"] <= 1], s[s["face_n"] >= 3]
    a, b = grp_wmean(t3, ["pitcher"], min_w=TTOP_MIN_W)["v"], grp_wmean(t1, ["pitcher"], min_w=TTOP_MIN_W)["v"]
    T["ttop"] = (a - b).dropna()
    # 투구수 구간 차이
    s["pcb"] = (s["pa_start_pitches"] // PC_BUCKET).astype(int)
    gb = grp_wmean(s, ["pitcher", "pcb"]); gb["v"] = gb["v"].where(gb["n"] >= PC_MIN_PA)
    fresh = gb["v"].xs(0, level="pcb")
    d = gb["v"].reset_index().rename(columns={"v": "bv"})
    d["delta"] = d["bv"] - d["pitcher"].map(fresh)
    T["pcd"] = d.dropna(subset=["delta"]).set_index(["pitcher", "pcb"])["delta"]
    # 회귀 모델용 프로필
    src_rows = src_pitch[src_pitch[TARGET].notna()]
    T["prof"] = lk.profiles(src_rows, spin_col)
    return T


def fit_model(T, fit_pa):
    X = lk.features_of(fit_pa, T["prof"])[FEATURES]
    ok = X.notna().all(axis=1).values
    sc, m = lk.fit(X[ok], fit_pa[TARGET].values[ok], fit_pa["season_weight"].values[ok])
    return sc, m


def layer_preds(pa, T, sc, m, params=APP, today=True):
    """층별 누적 예측. 회귀 모델 값이 없는 타석은 제외(층 간 같은 타석 비교)."""
    out = pd.DataFrame(index=pa.index)
    lg = T["lg"]
    out["L0"] = lg
    bh = pd.Series(list(zip(pa["batter"], pa["p_throws"]))).map(T["bh"]).values
    ps = pd.Series(list(zip(pa["pitcher"], pa["stand"]))).map(T["ps"]).values
    split = bh * ps / lg
    out["L1"] = np.where(np.isnan(split), lg, split)
    X = lk.features_of(pa, T["prof"])[FEATURES]
    ok = X.notna().all(axis=1).values
    mp = np.full(len(pa), np.nan)
    if ok.any():
        mp[ok] = m.predict(sc.transform(X.values[ok]))
    blend = np.where(np.isnan(split), mp, (split + mp) / 2)       # 앱: 둘 다 있으면 평균, 하나면 그 값
    out["L2"] = blend
    # 구장
    pf = pa["home_team"].map(T["pf"]).fillna(1.0).values
    bkey = pd.Series(list(zip(pa["batter"], pa["bat_home"])))
    brel = bkey.map(T["b_ha"]).values
    ball = pa["batter"].map(T["b_all"]).values
    d_b = np.where(np.isnan(brel) | np.isnan(ball), 0.0, 0.3 * (brel - ball))
    ph = 1 - pa["bat_home"]
    pkey = pd.Series(list(zip(pa["pitcher"], ph.values)))
    prel = pkey.map(T["p_ha"]).values
    pbase = ((pd.Series(list(zip(pa["pitcher"], [0] * len(pa)))).map(T["p_ha"]).values +
              pd.Series(list(zip(pa["pitcher"], [1] * len(pa)))).map(T["p_ha"]).values) / 2)
    d_p = np.where(np.isnan(prel) | np.isnan(pbase), 0.0, 0.3 * (prel - pbase))
    out["L3"] = (out["L2"].values + d_b + d_p) * pf
    # 3회전
    tt = pa["pitcher"].map(T["ttop"]).fillna(0.0).values * params["ttop_shrink"]
    out["L4a"] = out["L3"].values + np.where(pa["face_n"].values >= 3, tt, 0.0)
    # 투구수
    pcb = (pa["pa_start_pitches"] // PC_BUCKET).astype(int)
    dl = pd.Series(list(zip(pa["pitcher"], pcb))).map(T["pcd"]).fillna(0.0).values
    adj = np.clip(dl * params["pc_shrink"], -params["pc_cap"], params["pc_cap"])
    out["L4b"] = out["L4a"].values + adj
    out["_ok"] = ~np.isnan(out["L2"].values)
    return out


def today_features(pa):
    """각 타석 직전까지의 '오늘' 기록: 타자(균등 평균), 투수(0.93 감쇠 평균)"""
    pa = pa.sort_values(["game_pk", "at_bat_number"])
    g = pa.groupby(["game_pk", "batter"])["woba"]
    n_b = g.cumcount().values
    s_b = (g.cumsum() - pa["woba"]).values
    b_mean = np.where(n_b > 0, s_b / np.maximum(n_b, 1), np.nan)
    # 투수 감쇠 평균
    keys = (pa["game_pk"].astype(np.int64) * 100000 + pa["pitcher"].astype(np.int64)).values
    vals = pa["woba"].values
    n_p = np.zeros(len(pa)); p_mean = np.full(len(pa), np.nan)
    S = W = 0.0; cnt = 0; prev = None
    for i in range(len(pa)):
        if keys[i] != prev:
            S = W = 0.0; cnt = 0; prev = keys[i]
        n_p[i] = cnt
        if cnt > 0:
            p_mean[i] = S / W
        S = 0.93 * S + vals[i]; W = 0.93 * W + 1.0; cnt += 1
    return pd.DataFrame({"b_n": n_b, "b_mean": b_mean, "p_n": n_p, "p_mean": p_mean}, index=pa.index)


def apply_today(base, tf, is_starter, params, quad=True, pitcher_mode="decay"):
    """오늘 보정(타자+투수) 적용. quad=True면 n²/(n²+K²), False면 n/(n+K)."""
    def w(n, K):
        return n * n / (n * n + K * K) if quad else n / (n + K)
    val = base.copy()
    # 타자
    wb = w(tf["b_n"].values, params["b_K"])
    adj_b = np.where(tf["b_n"].values > 0, np.clip((np.nan_to_num(tf["b_mean"].values) - val) * wb, -params["b_cap"], params["b_cap"]), 0.0)
    val = val + adj_b
    # 투수(상대 투수의 오늘 투구 내용)
    K = np.where(is_starter, params["s_K"], params["r_K"]); cap = np.where(is_starter, params["s_cap"], params["r_cap"])
    n = tf["p_n"].values
    wp = n * n / (n * n + K * K) if quad else n / (n + K)
    adj_p = np.where(n > 0, np.clip((np.nan_to_num(tf["p_mean"].values) - val) * wp, -cap, cap), 0.0)
    return val + adj_p


def metrics(pred, y):
    err = pred - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    pm, ym = pred.mean(), y.mean()
    slope = float(np.sum((pred - pm) * (y - ym)) / max(np.sum((pred - pm) ** 2), 1e-12))
    corr = float(np.corrcoef(pred, y)[0, 1]) if pred.std() > 0 else np.nan
    return rmse, slope, corr


def layer_table(L, y, ok, names):
    rows = []
    prev = None
    for key, label in names:
        p = L[key].values[ok]
        rmse, slope, corr = metrics(p, y[ok])
        if prev is None:
            dm = se = z = np.nan
        else:
            diff = (p - y[ok]) ** 2 - (prev - y[ok]) ** 2          # 음수 = 이 층이 직전 층보다 정확
            dm, se = float(diff.mean()), float(diff.std() / np.sqrt(len(diff)))
            z = dm / se if se > 0 else np.nan
        rows.append(dict(layer=label, rmse=rmse, slope=slope, corr=corr, d_mse=dm, se=se, z=z, n=int(ok.sum())))
        prev = p
    return pd.DataFrame(rows)


def calib_by_n(resid, dev, n, edges):
    """resid=실제−예측, dev=오늘 평균−예측. 회귀 resid ~ b·dev 의 b(= 오늘 기록에 둘 최적 비중)를 n 구간별로"""
    rows = []
    for lo, hi in edges:
        m = (n >= lo) & (n <= hi) & ~np.isnan(dev)
        if m.sum() < 200:
            continue
        x, yv = dev[m], resid[m]
        b = float(np.sum(x * yv) / np.sum(x * x))
        se = float(np.sqrt(np.sum((yv - b * x) ** 2) / (m.sum() - 1) / np.sum(x * x)))
        rows.append(dict(n_range=f"{lo}-{hi}" if hi < 99 else f"{lo}+", PA=int(m.sum()), best_weight=b, se=se))
    return pd.DataFrame(rows)


def run():
    pitch, pa = load_pa()
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    if "season_weight" not in pa.columns:
        raise SystemExit("season_weight 컬럼이 없습니다 (season_weighting.load_combined_statcast 로 읽어야 합니다)")
    c1, c2 = period_cuts(pa)
    P1, P2, P3 = split_periods(pa, c1, c2)
    pit1, pit2, _ = split_periods(pitch, c1, c2)
    k = int(len(P2) * 2 / 3)
    P2a, P2b = P2.iloc[:k], P2.iloc[k:]
    print(f"구간: P1 ~{pd.Timestamp(c1).date()} / P2 ~{pd.Timestamp(c2).date()} / P3 이후 | 타석 P1 {len(P1):,} · P2 {len(P2):,} (튜닝 평가 {len(P2b):,}) · P3 {len(P3):,}")

    # ---- 튜닝 단계: 표는 P1, 회귀는 P2a, 평가는 P2b ----
    T1 = build_tables(P1, pit1, spin_col)
    sc1, m1 = fit_model(T1, P2a)
    names = [("L0", "L0 리그 평균"), ("L1", "L1 손 상대 스플릿"), ("L2", "L2 + 회귀 모델 평균"), ("L3", "L3 + 구장"),
             ("L4a", "L4a + 3회전"), ("L4b", "L4b + 투구수"), ("L5", "L5 + 오늘 타격감·투구 내용(현재 앱)")]

    def evaluate(Tab, sc, m, ev, label):
        L = layer_preds(ev, Tab, sc, m)
        tf = today_features(ev).reindex(ev.index)
        L["L5"] = apply_today(L["L4b"].values, tf, ev["is_starter"].values, APP)
        ok = L["_ok"].values & ~np.isnan(L["L5"].values)
        y = ev["woba"].values
        tab = layer_table(L, y, ok, names)
        print(f"\n[{label}] 층별 정확도 (정답=실제 wOBA, 타석 {int(ok.sum()):,}, 낮을수록 좋음; d_mse<0 이면 이 층이 직전 층보다 더 정확, |z|>2 면 유의)")
        print(tab.to_string(index=False, float_format=lambda v: f"{v:.5f}"))
        return L, tf, ok, tab

    L2b, tf2b, ok2b, _ = evaluate(T1, sc1, m1, P2b, "튜닝 구간 P2b")

    # ---- 상수 튜닝 (P2b) ----
    y2 = P2b["woba"].values
    best = {}
    print("\n[튜닝] 3회전 페널티 반영 배율 (1.0 = 앱 현재)")
    for sh in (0.0, 0.25, 0.5, 0.75, 1.0):
        p = L2b["L3"].values + np.where(P2b["face_n"].values >= 3, P2b["pitcher"].map(T1["ttop"]).fillna(0.0).values * sh, 0)
        print(f"  배율 {sh:.2f}: MSE {np.mean((p[ok2b]-y2[ok2b])**2):.6f}")
        best.setdefault("ttop", []).append((np.mean((p[ok2b] - y2[ok2b]) ** 2), sh))
    print("[튜닝] 투구수 보정 수축 계수 (앱 현재 0.3, 상한 0.025)")
    for sh in (0.0, 0.15, 0.3, 0.5, 0.75, 1.0):
        pr = dict(APP, pc_shrink=sh, ttop_shrink=APP["ttop_shrink"])
        L = layer_preds(P2b, T1, sc1, m1, pr)
        print(f"  수축 {sh:.2f}: MSE {np.mean((L['L4b'].values[ok2b]-y2[ok2b])**2):.6f}")
        best.setdefault("pc", []).append((np.mean((L["L4b"].values[ok2b] - y2[ok2b]) ** 2), sh))
    print("\n[튜닝] 오늘 보정 비중 — 이론적 최적: 실제−예측 ≈ b × (오늘 평균−예측) 의 b 를 타석 수 구간별로")
    resid = (y2 - L2b["L4b"].values)
    rows = []
    tb = calib_by_n(resid, tf2b["b_mean"].values - L2b["L4b"].values, tf2b["b_n"].values, [(1, 1), (2, 2), (3, 3), (4, 4), (5, 99)])
    tb.insert(0, "대상", "타자"); rows.append(tb)
    st = P2b["is_starter"].values
    for nm, msk, edges in (("선발투수", st, [(1, 5), (6, 11), (12, 17), (18, 99)]), ("불펜투수", ~st, [(1, 2), (3, 4), (5, 7), (8, 99)])):
        dev = tf2b["p_mean"].values - L2b["L4b"].values
        t = calib_by_n(np.where(msk, resid, np.nan), np.where(msk, dev, np.nan), tf2b["p_n"].values, edges)
        t.insert(0, "대상", nm); rows.append(t)
    cal = pd.concat(rows, ignore_index=True)
    print(cal.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("  (앱 현재 비중: 타자 n=2→3%·4→10%, 선발 12타석→8%, 불펜 5타석→6%. best_weight 가 이보다 훨씬 크면 올리고, 0 근처/음수면 줄이거나 뺄 것)")

    # 상수 격자 (타자·선발·불펜 각각 K, cap) — 제곱형 가중 사용
    print("\n[튜닝] 오늘 보정 상수 격자 (MSE 가 가장 낮은 값; '없음' = 오늘 보정 없음)")
    base = L2b["L4b"].values
    ref = np.mean((base[ok2b] - y2[ok2b]) ** 2)
    print(f"  오늘 보정 없음: MSE {ref:.6f}")
    for who, ks, caps in (("타자", (6, 12, 24, 48), (0.005, 0.015, 0.03)), ("선발", (20, 40, 80, 160), (0.01, 0.02, 0.04)), ("불펜", (10, 20, 40, 80), (0.005, 0.01, 0.02))):
        res = []
        for K in ks:
            for cap in caps:
                pr = dict(APP)
                if who == "타자": pr.update(b_K=K, b_cap=cap, s_cap=0, r_cap=0)
                elif who == "선발": pr.update(s_K=K, s_cap=cap, b_cap=0, r_cap=0)
                else: pr.update(r_K=K, r_cap=cap, b_cap=0, s_cap=0)
                v = apply_today(base, tf2b, st, pr)
                res.append((np.mean((v[ok2b] - y2[ok2b]) ** 2), K, cap))
        res.sort()
        cur = {"타자": (APP["b_K"], APP["b_cap"]), "선발": (APP["s_K"], APP["s_cap"]), "불펜": (APP["r_K"], APP["r_cap"])}[who]
        curv = [r for r in res if (r[1], r[2]) == cur]
        print(f"  {who}: 최적 K={res[0][1]}, 상한 ±{res[0][2]} → MSE {res[0][0]:.6f} (현재 K={cur[0]}, 상한 ±{cur[1]} → " + (f"{curv[0][0]:.6f}" if curv else "격자 밖") + ")")

    # ---- 최종 평가: 표는 P1+P2, 회귀는 P2 전체(P1 프로필) ----
    sc2, m2 = fit_model(T1, P2)
    T12 = build_tables(pd.concat([P1, P2]), pd.concat([pit1, pit2]), spin_col)
    _, _, _, tab = evaluate(T12, sc2, m2, P3, "최종 평가 P3")
    tab.to_csv("backtest_layers.csv", index=False)
    cal.to_csv("backtest_today_form.csv", index=False)
    print("\n저장됨: backtest_layers.csv, backtest_today_form.csv")


if __name__ == "__main__":
    run()
