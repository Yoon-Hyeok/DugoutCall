"""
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
입력: statcast_raw_*.parquet, ../data/sprint_speed.csv     산출물: backtest_situational.csv (참고용)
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
    # 실데이터는 널 허용 자료형(Float64/Int64, pd.NA)이 섞여 있어 numpy 연산이 깨지므로 숫자 열을 일반 float 로 통일
    for c in ["arm_angle", "on_1b", "on_2b", "on_3b", "outs_when_up", "hit_location", "estimated_ba_using_speedangle", "stand_num"] + [f"fielder_{i}" for i in range(2, 10)]:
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
    print(f"구간: 과거 P1+P2 {len(hist):,}타석 / 평가 P3 {len(P3):,}타석 (P3 ~ {pd.Timestamp(c2).date()} 이후)")

    T1 = B.build_tables(P1, pit1, spin_col)
    sc2, m2 = B.fit_model(T1, P2)
    T12 = B.build_tables(hist, pd.concat([pit1, pit2]), spin_col)
    X12 = V.extra_tables(hist, T12)
    D3 = V.Design(P3, T12, X12, sc2, m2)
    y, ok = D3.y, D3.ok
    base = D3.predict(APP_CFG)
    rm = float(np.sqrt(np.mean((base[ok] - y[ok]) ** 2)))
    print(f"기본 예측(앱 현재 구성 복제): RMSE {rm:.5f} (타석 {int(ok.sum()):,})")
    rows = []

    # ================= ① 암앵글 =================
    print("\n[1] 암앵글 × 손 상호작용 (정답 = 실제 wOBA, 기본 예측에 더함)")
    if "arm_angle" in hist.columns and hist["arm_angle"].notna().any():
        h = hist[hist["arm_angle"].notna()]
        parm = (h["arm_angle"] * h["season_weight"]).groupby(h["pitcher"]).sum() / h["season_weight"].groupby(h["pitcher"]).sum()
        mean_arm = float(parm.mean())
        hp = hist.copy()
        hp["arm"] = hp["pitcher"].map(parm); hp = hp[hp["arm"].notna()]
        hp["dev"] = hp["arm"] - mean_arm
        hp["opp"] = (hp["stand"] != hp["p_throws"]).astype(int)
        slopes = {}
        for o in (0, 1):
            g = hp[hp["opp"] == o]
            # 기본 예측이 없는 과거 구간이라 타구 질(xwOBA)을 통제: 실제 wOBA − xwOBA 가 아니라 wOBA 자체를 암앵글에 회귀 (보수적: 과거 구간 같은 방식)
            x = g["dev"].values; yy = (g["woba"] - g[TARGET]).values
            slopes[o] = float(np.cov(x, yy)[0, 1] / np.var(x)) if len(g) > 100 else 0.0
        print(f"    과거에서 구한 기울기(실제 wOBA − xwOBA 에 회귀): 같은손 {slopes[0]:+.6f} / 반대손 {slopes[1]:+.6f}  (앱 {ARM_SAME:+.6f} / {ARM_OPP:+.6f}), 평균 암앵글 {mean_arm:.1f}° (앱 {ARM_MEAN_APP})")
        arm3 = P3["pitcher"].map(parm).values
        opp3 = (P3["stand"].values != P3["p_throws"].values)
        dev3 = np.where(np.isnan(arm3), 0.0, arm3 - mean_arm)
        sl = np.where(opp3, slopes[1], slopes[0])
        sl_app = np.where(opp3, ARM_OPP, ARM_SAME)
        compare(rows, "앱 고정 기울기 (평균 37.75° 기준)", base, base + np.where(np.isnan(arm3), 0.0, sl_app * (arm3 - ARM_MEAN_APP)), y, ok, "암앵글")
        compare(rows, "과거에서 새로 구한 기울기 ×1.0", base, base + sl * dev3, y, ok, "암앵글")
        compare(rows, "과거에서 새로 구한 기울기 ×0.5", base, base + 0.5 * sl * dev3, y, ok, "암앵글")
    else:
        print("    arm_angle 열이 없어 생략")

    # ================= ② 주자 =================
    print("\n[2] 주자 효과")
    for c in ("on_1b", "on_2b", "on_3b"):
        for df_ in (hist, P3):
            df_[c] = pd.to_numeric(df_[c], errors="coerce")
    def runner_on(d):
        return (d["on_1b"].notna() | d["on_2b"].notna() | d["on_3b"].notna()).values
    h_on, p_on = runner_on(hist), runner_on(P3)
    hg = hist.copy(); hg["on"] = h_on
    # 투수별 스트레치 페널티 (앱: xwOBA 기준, 가중표본 20 이상)
    st = {}
    for pid, g in hg.groupby("pitcher"):
        a, b = g[g["on"]], g[~g["on"]]
        if a["season_weight"].sum() < 20 or b["season_weight"].sum() < 20:
            continue
        st[pid] = (wm(a[TARGET], a["season_weight"]) - wm(b[TARGET], b["season_weight"]), len(a))
    stp = P3["pitcher"].map(lambda p: st.get(p, (np.nan, 0))[0]).values
    stn = P3["pitcher"].map(lambda p: st.get(p, (np.nan, 0))[1]).values
    d_app = np.where(p_on & ~np.isnan(stp), stp, 0.0)
    compare(rows, "투수별 스트레치 페널티 (앱: 주자 있을 때만 더함)", base, base + d_app, y, ok, "주자")
    for K in (100, 300, 1000):
        compare(rows, f"투수별 스트레치 페널티 수축 K={K}", base, base + np.where(p_on & ~np.isnan(stp), stp * stn / (stn + K), 0.0), y, ok, "주자")
    # 공통: 실제 wOBA − xwOBA 의 주자 유무별 평균 차이 (기본 예측이 xwOBA 계열이라 주자 상태에 따른 틈을 메움)
    gap = hg["woba"] - hg[TARGET]
    gap_all = wm(gap, hg["season_weight"])
    g_on = wm(gap[hg["on"]], hg.loc[hg["on"], "season_weight"]) - gap_all
    g_off = wm(gap[~hg["on"]], hg.loc[~hg["on"], "season_weight"]) - gap_all
    print(f"    공통 주자 상태 효과(실제 wOBA − xwOBA 기준, 평균 대비): 주자 있음 {g_on:+.4f} / 없음 {g_off:+.4f}")
    compare(rows, "공통 효과 (주자 유무 두 상태 모두 보정)", base, base + np.where(p_on, g_on, g_off), y, ok, "주자")
    # 발 빠른 주자 위협
    spd = {}
    p_ = os.path.join(DATA, "sprint_speed.csv")
    if os.path.exists(p_):
        t = pd.read_csv(p_); spd = dict(zip(t["mlbam_id"].astype(int), t["sprint_speed"].astype(float)))
    def fast_flag(d):
        r1 = d["on_1b"].map(lambda v: spd.get(int(v), 0) >= FAST if pd.notna(v) else False)
        r2 = d["on_2b"].map(lambda v: spd.get(int(v), 0) >= FAST if pd.notna(v) else False)
        return (r1 | r2).values
    if spd:
        hg["fast"] = fast_flag(hist); fast3 = fast_flag(P3)
        print(f"    발 빠른 주자(≥{FAST}ft/s)가 1·2루에 있는 타석: 과거 {hg['fast'].mean():.1%} / P3 {fast3.mean():.1%}")
        # 앱: 투수별 (빠른 주자 상황 xwOBA − 주자 있는 상황 xwOBA), 가중표본 15 이상
        th = {}
        for pid, g in hg[hg["on"]].groupby("pitcher"):
            f_ = g[g["fast"]]
            if f_["season_weight"].sum() >= 15:
                th[pid] = (wm(f_[TARGET], f_["season_weight"]) - wm(g[TARGET], g["season_weight"]), len(f_))
        thp = P3["pitcher"].map(lambda p: th.get(p, (np.nan, 0))[0]).values
        thn = P3["pitcher"].map(lambda p: th.get(p, (np.nan, 0))[1]).values
        gen_th = wm(hg.loc[hg["on"] & hg["fast"], "woba"] - hg.loc[hg["on"] & hg["fast"], TARGET], hg.loc[hg["on"] & hg["fast"], "season_weight"]) - \
            wm(hg.loc[hg["on"] & ~hg["fast"], "woba"] - hg.loc[hg["on"] & ~hg["fast"], TARGET], hg.loc[hg["on"] & ~hg["fast"], "season_weight"])
        print(f"    공통 위협 효과(빠른 주자 − 그 외 주자, 실제 wOBA − xwOBA 기준) {gen_th:+.4f}")
        b2 = base + np.where(p_on, g_on, g_off)           # 공통 주자 효과 위에서 비교
        compare(rows, "발 빠른 주자: 투수별 위협 (앱)", b2, b2 + np.where(fast3 & ~np.isnan(thp), thp, 0.0), y, ok, "주자")
        compare(rows, "발 빠른 주자: 투수별 위협 수축 K=100", b2, b2 + np.where(fast3 & ~np.isnan(thp), thp * thn / (thn + 100), 0.0), y, ok, "주자")
        compare(rows, "발 빠른 주자: 공통 위협", b2, b2 + np.where(fast3, gen_th, 0.0), y, ok, "주자")
    else:
        print("    sprint_speed.csv 가 없어 발 빠른 주자 부분 생략")

    # ================= ③ 병살 =================
    print("\n[3] 병살 — 병살 발생 예측력 (1루 주자·2아웃 미만 상황)")
    def dp_opp(d):
        return (d["on_1b"].notna() & (d["outs_when_up"] < 2)).values
    ho, po = dp_opp(hist), dp_opp(P3)
    H, Pp = hist[ho].copy(), P3[po].copy()
    is_dp = lambda d: d["events"].astype(str).str.contains("double_play").astype(float)
    H["dp"], Pp["dp"] = is_dp(H), is_dp(Pp)
    L = float(H["dp"].mean())
    print(f"    기회 {len(Pp):,}건, 병살 {int(Pp['dp'].sum())}건 ({Pp['dp'].mean():.2%}); 과거 리그 평균 {L:.2%}")
    gb_flag = lambda d: (d["bb_type"].astype(str) == "ground_ball").astype(float) if "bb_type" in d.columns else pd.Series(0.0, index=d.index)
    hall = hist[hist["type"] == "X"] if "type" in hist.columns else hist
    pgb = (gb_flag(hall).groupby(hall["pitcher"]).mean()); bgb = (gb_flag(hall).groupby(hall["batter"]).mean())
    pgb_m = float(gb_flag(hall).mean())
    ps = H.groupby("pitcher")["dp"].agg(["sum", "size"]); bs = H.groupby("batter")["dp"].agg(["sum", "size"])
    y_dp = Pp["dp"].values
    def pred_dp(K, use_p=True, use_b=True, prior_only=False):
        def rate(ids, tab, gbt):
            n = ids.map(tab["size"]).fillna(0).values; s = ids.map(tab["sum"]).fillna(0).values
            gb = ids.map(gbt).values
            prior = np.where(np.isnan(gb), L, L * gb / pgb_m)
            return prior if prior_only else (s + prior * K) / (n + K)
        pr = rate(Pp["pitcher"], ps, pgb) if use_p else np.full(len(Pp), L)
        br = rate(Pp["batter"], bs, bgb) if use_b else np.full(len(Pp), L)
        return np.clip(br * pr / L, 0, 1)
    lg_pred = np.full(len(Pp), L)
    def cmp_dp(label, p):
        d = (p - y_dp) ** 2 - (lg_pred - y_dp) ** 2
        se = d.std() / np.sqrt(len(d)); z = d.mean() / se
        print(f"    {label}: 리그 평균 대비 제곱오차 차이 {d.mean():+.6f} (z {z:+.2f}){'  ◀ 개선' if z < -2 else '  (악화)' if z > 2 else ''}")
        rows.append(dict(층="병살", 변형=label, 차이=d.mean(), se=se, z=z))
    cmp_dp("앱 방식 (투수×타자, 땅볼율 기반 수축 K=30)", pred_dp(30))
    cmp_dp("땅볼율만으로 예측 (기록 무시)", pred_dp(30, prior_only=True))
    cmp_dp("앱 방식 K=100", pred_dp(100)); cmp_dp("앱 방식 K=300", pred_dp(300))
    cmp_dp("투수만", pred_dp(30, use_b=False)); cmp_dp("타자만", pred_dp(30, use_p=False))

    # ================= ④ 시프트 =================
    print("\n[4] 시프트")
    if "if_fielding_alignment" in pitch.columns:
        pf = pitch[pitch["if_fielding_alignment"].notna()].copy()
        pf["shifted"] = pf["if_fielding_alignment"].astype(str).str.lower() != "standard"
        by_year = pf.groupby(pf["game_date"].dt.year)["shifted"].agg(["size", "mean"])
        print("    시즌별 시프트(내야 정렬 'standard' 아님) 투구 비율:")
        print(by_year.to_string(float_format=lambda v: f"{v:.3f}"))
        sh = pa[pa["if_fielding_alignment"].notna()].copy(); sh["shifted"] = sh["if_fielding_alignment"].astype(str).str.lower() != "standard"
        shh = sh[sh["game_date"] < c2]; shp = sh[sh["game_date"] >= c2]
        print(f"    타석 기준: 과거 {shh['shifted'].mean():.1%} ({int(shh['shifted'].sum()):,}) / P3 {shp['shifted'].mean():.1%} ({int(shp['shifted'].sum()):,})")
        def delta_tab(d):
            g = d.groupby(["batter", "shifted"]).agg(gap=("woba", "mean"), x=(TARGET, "mean"), n=("woba", "size")).unstack("shifted")
            return g
        try:
            a, b = delta_tab(shh), delta_tab(shp)
            ok_b = a.index.intersection(b.index)
            def dl(g):
                return (g[("x", True)] - g[("x", False)]).where((g[("n", True)] >= 15) & (g[("n", False)] >= 15))
            da, db = dl(a).reindex(ok_b), dl(b).reindex(ok_b)
            both = da.notna() & db.notna()
            if both.sum() >= 20:
                print(f"    타자별 시프트 효과(시프트 − 정상 xwOBA)의 과거↔P3 상관: {np.corrcoef(da[both], db[both])[0, 1]:+.3f} (타자 {int(both.sum())}명)")
            else:
                print(f"    P3에서 표본 15타석 이상을 만족하는 타자가 {int(both.sum())}명뿐이라 재현성 검정 불가")
        except Exception as e:  # noqa
            print("    재현성 검정 생략:", e)
        rows.append(dict(층="시프트", 변형="P3 시프트 타석 비율", 차이=float(shp["shifted"].mean())))
    else:
        print("    if_fielding_alignment 열이 없어 생략")

    # ================= ⑤ 수비 =================
    print("\n[5] 수비 — 과거 포지션별 수비 계수가 다음 구간 타구의 (안타 − 기대안타율)을 예측하는가")
    HIT = {"single", "double", "triple", "home_run"}
    need = ["type", "hit_location", "estimated_ba_using_speedangle"]
    if all(c in pa.columns for c in need) and all(f"fielder_{i}" in pa.columns for i in range(3, 10)):
        bip = pa[(pa["type"] == "X") & pa["hit_location"].notna() & pa["estimated_ba_using_speedangle"].notna()].copy()
        bip["hit_location"] = bip["hit_location"].astype(int)
        bip = bip[bip["hit_location"].between(3, 9)]
        bip["resid"] = bip["events"].isin(HIT).astype(float) - bip["estimated_ba_using_speedangle"].astype(float)
        def with_fielder(d):
            f = np.full(len(d), np.nan)
            for loc in range(3, 10):
                m_ = (d["hit_location"].values == loc)
                f[m_] = pd.to_numeric(d.loc[m_, f"fielder_{loc}"], errors="coerce").values
            d = d.copy(); d["fid"] = f
            return d[d["fid"].notna()]
        bh, bp = with_fielder(bip[bip["game_date"] < c2]), with_fielder(bip[bip["game_date"] >= c2])
        tab = bh.groupby(["fid", "hit_location"]).apply(lambda g: pd.Series({"f": wm(g["resid"], g["season_weight"]), "wn": g["season_weight"].sum(), "n": len(g)}), include_groups=False)
        tab = tab[tab["wn"] >= 15]
        key = pd.MultiIndex.from_arrays([bp["fid"].values, bp["hit_location"].values])
        fac = tab["f"].reindex(key).values
        n_h = tab["n"].reindex(key).values
        m_ = ~np.isnan(fac)
        r = bp["resid"].values[m_]; f = fac[m_]; nh = n_h[m_]
        print(f"    P3 타구 {len(bp):,}개 중 과거 계수가 있는 타구 {int(m_.sum()):,}개 (계수 {len(tab):,}건; 수비수 평균 계수 {f.mean():+.4f}, 표준편차 {f.std():.4f})")
        if m_.sum() > 100:
            f0 = f - f.mean()
            slope = float((f0 * (r - r.mean())).sum() / (f0 ** 2).sum())
            se = float(np.sqrt(((r - r.mean() - slope * f0) ** 2).sum() / (len(r) - 2) / (f0 ** 2).sum()))
            print(f"    P3 (안타 − 기대안타율) 을 과거 계수에 회귀한 기울기 {slope:+.3f} (se {se:.3f}, t {slope / se:+.2f}); 상관 {np.corrcoef(f, r)[0, 1]:+.4f}")
            print("    (기울기 = 앞으로 얼마나 유지되는가. 앱은 계수 × 0.3 을 쓰므로 0.3 부근이면 적절, 0 이면 노이즈)")
            rows.append(dict(층="수비", 변형="BIP 기울기", 차이=slope, se=se, z=slope / se))
            for lo, hi in ((15, 60), (60, 150), (150, 10**6)):
                mm = (nh >= lo) & (nh < hi)
                if mm.sum() > 200:
                    f1 = f[mm] - f[mm].mean(); r1 = r[mm]
                    s1 = float((f1 * (r1 - r1.mean())).sum() / (f1 ** 2).sum())
                    print(f"      과거 타구 수 {lo}~{hi if hi < 10**6 else '∞'}: 기울기 {s1:+.3f} (타구 {int(mm.sum()):,})")
    else:
        print("    필요한 열(type, hit_location, 기대안타율, fielder_3~9)이 없어 생략")

    pd.DataFrame(rows).to_csv("backtest_situational.csv", index=False, encoding="utf-8-sig")
    print("\n  -> backtest_situational.csv 에도 저장")


if __name__ == "__main__":
    run()
