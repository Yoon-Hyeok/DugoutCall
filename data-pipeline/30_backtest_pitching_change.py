"""
투수 교체 추천 신호 vs 실제 감독의 교체
------------------------------------------------------------
질문: 앱이 '투수 교체 검토'를 띄우는 조건(상황 중요도, 투구수, 3회전 페이드, 오늘 부진)이 실제 감독의 교체와 얼마나 맞는가?
      어떤 신호가 교체를 잘 설명하고, 어떤 기준값이 현실과 어긋나는가?

방법
  · 판단 시점 = 각 타석 직전. 정답 = 그 타석에서 투수가 바뀌었는가(= 이전 타석의 투수가 내려갔는가), 같은 경기·같은 수비 팀 기준.
  · 선수 기준값(3회전 페널티, 투수 평소 허용 xwOBA, 타자 xwOBA)은 과거 구간(P1+P2)에서만 만들고, 평가는 P3 경기.
  · 앱의 신호를 같은 정의로 옮김: 상황 중요도(leverage; 주자 발 빠름 항목은 제외), 투구수 '많음'(선발 90구·불펜 20구),
    3회전 페이드(face≥3 & 페널티≥0.03), 오늘 부진(오늘 보정 ≥ 상한의 2/3), 앱의 교체 검토 조건 근사.
  · 대안 투수와의 xwOBA 차이(marginThreshold)는 불펜 구성에 달려 복원할 수 없어, '차이 조건은 충족한다고 가정'한 상한 근사입니다.

출력: ① 교체율(역할별·투구수 구간별) ② 앱 규칙 근사의 정밀도·재현율·리프트 ③ 신호별 AUC ④ 로지스틱 회귀 계수

주의: 실제 교체에는 부상·퇴장·불펜 가용성·마무리 투입 등 Statcast로 알 수 없는 이유가 섞여 있습니다.
      "감독이 교체한 타석을 앱이 얼마나 짚어내는가"이지 "교체가 옳았는가"가 아닙니다.

    python 30_backtest_pitching_change.py
입력: statcast_raw_*.parquet     산출물: backtest_pitching_change.csv (참고용)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, TARGET
from leverage_table import MODE as LEV_MODE, lev_score

TOP = importlib.import_module("28_backtest_layers")     # build_tables 재사용
T_LINE = importlib.import_module("29_backtest_lineup")  # starters_table 재사용

PITCH_HIGH = {"선발": 90, "불펜": 20}
TODAY = {"선발": (40, 0.02), "불펜": (20, 0.01)}      # 앱의 현재 K, 상한


def leverage(inning, diff_def, outs, b1, b2, b3, slot, rate_gap, top=None, lead=None):
    """상황 중요도. 기본은 앱과 같은 LI 표 기준(top: 초 여부, lead: 수비 팀 기준 앞선 점수 — 부호 있음).
    LEV_MODE=old 이면 예전 합산 점수(App.jsx leverage() 수비 모드 이식, diff_def = |점수차|, 주자 발 빠름 항목 제외)."""
    if LEV_MODE != "old" and top is not None and lead is not None:
        # 초에는 홈팀이 수비 → 홈−원정 = 수비 기준 앞선 점수, 말에는 부호 반대
        return lev_score(inning, top, outs, b1, b2, b3, lead if top else -lead)
    s = 0
    s += 3 if inning >= 9 else 2 if inning >= 7 else 1 if inning >= 5 else 0
    if inning >= 3:
        s += 3 if diff_def <= 1 else 2 if diff_def <= 2 else 1 if diff_def <= 4 else 0
    s += 2 - outs
    s += 1 * b1 + 2 * b2 + 3 * b3
    if b1 and outs < 2:
        s += 1
    if slot is not None and 3 <= slot <= 5:
        s += 1
    if rate_gap is not None:
        s += 1 if rate_gap >= 0.03 else -1 if rate_gap <= -0.03 else 0
    return max(0, s)


def build_events(pitch):
    """타석 단위 표: 타석 시작 시점의 상태(첫 투구 행)와 타석 종료 시점의 정보(마지막 투구 행)"""
    p = pitch.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    keys = ["game_pk", "at_bat_number"]
    first = p.groupby(keys, sort=False).head(1).set_index(keys)
    last = p.groupby(keys, sort=False).tail(1)
    last = last[last["events"].notna()].set_index(keys)
    pa = last[["game_date", "fielding_team", "batting_team", "pitcher", "batter", "inning", "pitches_before"]].copy()
    pa["pitches_end"] = pa["pitches_before"] + 1       # 이 타석 마지막 투구까지의 누적 투구수(마지막 투구 포함)
    f = first.reindex(pa.index)
    pa["outs"] = f["outs_when_up"].values
    pa["top"] = f["inning_topbot"].astype(str).str.lower().str.startswith("t").values
    for c, nm in (("on_1b", "b1"), ("on_2b", "b2"), ("on_3b", "b3")):
        pa[nm] = f[c].notna().astype(int).values
    if "fld_score" in f.columns and "bat_score" in f.columns:
        pa["diff_def"] = (f["fld_score"] - f["bat_score"]).values       # 수비 팀 기준 점수차(+ = 앞섬)
    else:
        home_field = pa["fielding_team"].values == f["home_team"].values
        pa["diff_def"] = np.where(home_field, f["home_score"] - f["away_score"], f["away_score"] - f["home_score"]).astype(float)
    if "woba_denom" in last.columns:
        pa["woba"] = np.where(last["woba_denom"] == 1, last["woba_value"], np.nan)
    else:
        pa["woba"] = last["woba_value"].values
    return pa.reset_index().sort_values(["game_pk", "fielding_team", "at_bat_number"]).reset_index(drop=True)


def decision_rows(pa, tables, slot_lookup, base_x, bat_rate, lg):
    """각 타석 k(k≥2) 직전의 판단 상태. 내려갈 투수 = 같은 수비 팀의 직전 타석 투수"""
    rows = []
    for (gp, _), g in pa.groupby(["game_pk", "fielding_team"], sort=False):
        pit = g["pitcher"].values
        starter = pit[0]
        S = {}; W = {}; cnt = {}; faces = {}
        for i in range(len(g)):
            pi = pit[i]
            if i > 0:
                out = pit[i - 1]
                is_st = (out == starter)
                role = "선발" if is_st else "불펜"
                n_end = g["pitches_end"].values[i - 1]
                bat = g["batter"].values[i]
                face = faces.get((out, bat), 0) + 1
                tday = S.get(out, 0.0) / W[out] if W.get(out, 0) > 0 else np.nan
                npa = cnt.get(out, 0)
                K, cap = TODAY[role]
                base = base_x.get(out, np.nan)
                adj = 0.0
                if npa > 0 and not np.isnan(base) and not np.isnan(tday):
                    w = npa * npa / (npa * npa + K * K)
                    adj = float(np.clip((tday - base) * w, -cap, cap))
                rows.append(dict(
                    game_pk=gp, date=g["game_date"].values[i], role=role, inning=int(g["inning"].values[i]), outs=int(g["outs"].values[i]),
                    b1=g["b1"].values[i], b2=g["b2"].values[i], b3=g["b3"].values[i], diff=abs(g["diff_def"].values[i]), top=bool(g["top"].values[i]),
                    lead=g["diff_def"].values[i], pitches=int(n_end), face=face,
                    ttop=tables["ttop"].get(out, np.nan), today_adj=adj, today_cap=cap,
                    slot=slot_lookup.get((gp, g["batting_team"].values[i], bat)), brate=bat_rate.get(bat, np.nan),
                    pulled=int(pi != out)))
            # 이 타석 결과 반영 (투수 pi 의 오늘 기록, 타자-투수 맞대결 횟수)
            v = g["woba"].values[i]
            if not np.isnan(v):
                S[pi] = 0.93 * S.get(pi, 0.0) + v; W[pi] = 0.93 * W.get(pi, 0.0) + 1.0
            else:
                S[pi] = 0.93 * S.get(pi, 0.0); W[pi] = 0.93 * W.get(pi, 0.0)
            cnt[pi] = cnt.get(pi, 0) + 1
            faces[(pi, g["batter"].values[i])] = faces.get((pi, g["batter"].values[i]), 0) + 1
    d = pd.DataFrame(rows)
    d["rate_gap"] = d["brate"] - lg
    d["lev"] = [leverage(a, b, c, e, f, h, (None if pd.isna(s) else int(s)), (None if pd.isna(r) else r), tp, ld)
                for a, b, c, e, f, h, s, r, tp, ld in zip(d["inning"], d["diff"], d["outs"], d["b1"], d["b2"], d["b3"], d["slot"], d["rate_gap"], d["top"], d["lead"])]
    return d


def app_rule(d):
    """App.jsx 의 '교체 검토' 조건(대안 xwOBA 차이 조건 제외)을 그대로"""
    high = np.where(d["role"] == "선발", d["pitches"] >= PITCH_HIGH["선발"], d["pitches"] >= PITCH_HIGH["불펜"])
    today_bad = d["today_adj"] >= 0.67 * d["today_cap"]
    fading = (d["face"] >= 3) & (d["ttop"] >= 0.03)
    early = (d["role"] == "선발") & (d["inning"] < 5) & ~high
    bypass = ~early & high   # 오늘 부진·3회전 페이드는 우회·완화에 쓰지 않음(이미 예상 xwOBA에 반영)
    eff_min = np.where((d["role"] == "선발") & (d["inning"] < 5), 16, 8)
    flag = (d["inning"] >= 3) & ((d["lev"] >= eff_min) | bypass)
    return flag.values, dict(high=high, today_bad=today_bad.values, fading=fading.values)


def auc(score, y):
    r = pd.Series(score).rank().values
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 > 0 and n0 > 0 else np.nan


def run():
    pitch, pa_f = load_pa()
    _, c2 = period_cuts(pa_f)
    hist = pa_f[pa_f["game_date"] < c2]
    pit_hist = pitch[pitch["game_date"] < c2]
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    tables = TOP.build_tables(hist, pit_hist, spin_col)
    base_x = (hist[TARGET] * hist["season_weight"]).groupby(hist["pitcher"]).sum() / hist["season_weight"].groupby(hist["pitcher"]).sum()
    bat_rate = (hist[TARGET] * hist["season_weight"]).groupby(hist["batter"]).sum() / hist["season_weight"].groupby(hist["batter"]).sum()
    lg = tables["lg"]
    test_pitch = pitch[pitch["game_date"] >= c2]
    st = T_LINE.starters_table(test_pitch)
    slot_lookup = {(g, t, b): s for g, t, b, s in zip(st["game_pk"], st["batting_team"], st["batter"], st["slot"])}
    ev = build_events(test_pitch)
    d = decision_rows(ev, tables, slot_lookup, base_x.to_dict(), bat_rate.to_dict(), lg)
    d = d[d["inning"] >= 1]
    print(f"평가 구간 P3 (~{pd.Timestamp(c2).date()} 이후): 판단 시점 {len(d):,}개, 실제 교체 {int(d['pulled'].sum()):,}회 ({d['pulled'].mean():.1%})")

    out_rows = []
    print("\n[1] 교체율 (타석 직전 기준)")
    for role, g in d.groupby("role"):
        print(f"  {role}: 판단 {len(g):,}, 교체율 {g['pulled'].mean():.1%}")
    st_d = d[d["role"] == "선발"]
    bins = [0, 59, 74, 89, 99, 109, 999]
    lab = ["≤59", "60-74", "75-89", "90-99", "100-109", "110+"]
    t = st_d.groupby(pd.cut(st_d["pitches"], bins=[-1] + bins[1:], labels=lab), observed=True)["pulled"].agg(["size", "mean"])
    print("  선발 투구수 구간별 교체율 (앱 기준: 많음=90구):")
    print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    t2 = st_d.groupby("inning")["pulled"].agg(["size", "mean"])
    print("  선발 이닝별 교체율:"); print(t2.to_string(float_format=lambda v: f"{v:.3f}"))

    flag, parts = app_rule(d)
    y = d["pulled"].values
    print("\n[2] 앱 '교체 검토' 조건 근사 (대안 차이 조건은 충족한다고 가정한 상한)")
    for role in ("선발", "불펜", "전체"):
        m = np.ones(len(d), bool) if role == "전체" else (d["role"] == role).values
        f, yy = flag[m], y[m]
        prec = yy[f].mean() if f.sum() else np.nan
        rec = f[yy == 1].mean() if (yy == 1).sum() else np.nan
        print(f"  {role}: 검토 {f.mean():.1%} 타석 / 정밀도 {prec:.1%} (기준 교체율 {yy.mean():.1%}, 리프트 {prec / yy.mean():.2f}x) / 재현율 {rec:.1%}")
        out_rows.append(dict(대상=role, 검토비율=f.mean(), 정밀도=prec, 기준교체율=yy.mean(), 재현율=rec))
    print("  신호별 단독 발동 시 교체율:")
    for nm, arr in (("투구수 많음", parts["high"]), ("오늘 부진", parts["today_bad"]), ("3회전 페이드", parts["fading"])):
        arr = np.asarray(arr)
        print(f"    {nm}: 발동 {arr.mean():.1%} 타석, 교체율 {y[arr].mean() if arr.sum() else float('nan'):.1%} (미발동 {y[~arr].mean():.1%})")

    print("\n[3] 신호별 단독 AUC (0.5=무관, 1=완벽)")
    for nm, sc in (("투구수", d["pitches"]), ("상황 중요도", d["lev"]), ("이닝", d["inning"]), ("점수 접전(−|점수차|)", -d["diff"]),
                   ("3회전 회차", d["face"]), ("오늘 보정(부진 +)", d["today_adj"]), ("3회전 페널티", d["ttop"].fillna(0))):
        a_all = auc(sc.values, y)
        a_st = auc(sc[d["role"] == "선발"].values, y[(d["role"] == "선발").values])
        a_rp = auc(sc[d["role"] == "불펜"].values, y[(d["role"] == "불펜").values])
        print(f"  {nm}: 전체 {a_all:.3f} · 선발 {a_st:.3f} · 불펜 {a_rp:.3f}")
        out_rows.append(dict(대상=f"AUC {nm}", 전체=a_all, 선발=a_st, 불펜=a_rp))

    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        print("\n[4] 로지스틱 회귀 (표준화 계수; 양수 = 교체 가능성↑) — 앞 2/3 학습, 뒤 1/3 AUC")
        feats = ["pitches", "inning", "lev", "face", "today_adj", "outs", "lead"]
        for role in ("선발", "불펜"):
            g = d[d["role"] == role].sort_values("date")
            X = g[feats].fillna(0).values; yy = g["pulled"].values
            k = int(len(g) * 2 / 3)
            sc = StandardScaler().fit(X[:k]); m = LogisticRegression(max_iter=300).fit(sc.transform(X[:k]), yy[:k])
            a = auc(m.predict_proba(sc.transform(X[k:]))[:, 1], yy[k:])
            print(f"  {role}: AUC {a:.3f} | " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(feats, m.coef_[0])))
            out_rows.append(dict(대상=f"로지스틱 {role}", AUC=a, **{f: c for f, c in zip(feats, m.coef_[0])}))
    except ImportError:
        pass
    # ---- [6] 선발 요구 개선폭(앱 marginThreshold) 구간별 실제 교체율: 요구폭이 낮을수록 교체율이 높아야 함 ----
    st6 = d[d["role"] == "선발"].copy()
    pr = np.maximum(st6["pitches"] / 80.0, 0.12); ir = np.maximum(st6["inning"] / 7.0, 0.3)
    st6["margin"] = np.minimum(0.02 / (pr ** 0.7 * ir ** 0.3), 0.12)
    mb = pd.cut(st6["margin"], [0, 0.0125, 0.0175, 0.025, 0.04, 0.07, 0.121], labels=["<.0125", ".0125-.0175", ".0175-.025", ".025-.04", ".04-.07", ">.07"])
    t6 = st6.groupby(mb, observed=True)["pulled"].agg(["size", "mean"])
    print("\n[6] 선발 요구 개선폭 구간별 실제 교체율 (요구폭이 낮을수록 교체율이 높아야 앱 기준과 맞음)")
    print(t6.to_string(float_format=lambda v: f"{v:.3f}"))
    for k_, r_ in t6.iterrows():
        out_rows.append(dict(대상=f"선발 요구폭 {k_}", 검토비율=r_["size"], 기준교체율=r_["mean"]))

    # ---- [5] 불펜 교체 상세: 기준값을 정하기 위한 표 ----
    rp = d[d["role"] == "불펜"].copy()
    rp["inning_start"] = ((rp["outs"] == 0) & (rp["b1"] + rp["b2"] + rp["b3"] == 0)).astype(int)
    print("\n[5] 불펜 교체 상세 (판단 시점 %s개, 교체율 %.1f%%)" % (f"{len(rp):,}", 100 * rp["pulled"].mean()))
    t = rp.groupby(pd.cut(rp["pitches"], [-1, 9, 14, 19, 24, 29, 999], labels=["≤9", "10-14", "15-19", "20-24", "25-29", "30+"]), observed=True)["pulled"].agg(["size", "mean"])
    print("  투구수 구간별 교체율:"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    t = rp.groupby("inning_start")["pulled"].agg(["size", "mean"])
    print("  이닝 시작(아웃 0·주자 없음) 여부별 교체율 (1=이닝 시작):"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    t = rp.groupby("outs")["pulled"].agg(["size", "mean"])
    print("  아웃카운트별 교체율:"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    t = rp.groupby(pd.cut(rp["lev"], [-1, 5, 9, 12, 99], labels=["≤5", "6-9", "10-12", "13+"]), observed=True)["pulled"].agg(["size", "mean"])
    print("  상황 중요도(leverage)별 교체율:"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    print("  불펜 투구수 기준값별 (투구수 ≥ X 일 때) 정밀도 / 재현율 / 검토 비율:")
    for x in (10, 15, 20, 25, 30):
        f = (rp["pitches"] >= x).values; yy = rp["pulled"].values
        print(f"    ≥{x}구: 검토 {f.mean():.1%} · 정밀도 {yy[f].mean():.1%} · 재현율 {f[yy == 1].mean():.1%}")
        out_rows.append(dict(대상=f"불펜 투구수≥{x}", 검토비율=f.mean(), 정밀도=yy[f].mean(), 재현율=f[yy == 1].mean()))
    f = (rp["inning_start"] == 1).values; yy = rp["pulled"].values
    print(f"    이닝 시작만: 검토 {f.mean():.1%} · 정밀도 {yy[f].mean():.1%} · 재현율 {f[yy == 1].mean():.1%}")
    for x in (15, 20):
        f = ((rp["pitches"] >= x) & (rp["inning_start"] == 1)).values
        print(f"    ≥{x}구 & 이닝 시작: 검토 {f.mean():.1%} · 정밀도 {yy[f].mean():.1%} · 재현율 {f[yy == 1].mean():.1%}")
    pd.DataFrame(out_rows).to_csv("backtest_pitching_change.csv", index=False)
    print("저장됨: backtest_pitching_change.csv")


if __name__ == "__main__":
    run()
