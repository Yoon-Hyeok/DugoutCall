"""
대타·대주자·대수비 추천 신호 vs 실제 감독의 교체
------------------------------------------------------------
질문: 앱이 대타 / 대주자 / 대수비를 '고려하라'고 띄우는 조건이 실제 감독의 교체와 얼마나 맞는가?
      어떤 신호가 교체를 잘 설명하는가?

실제 교체를 Statcast 투구 데이터에서 이렇게 찾습니다
  · 대타   : 팀 타석 순서(i번째 타석 → 타순 i%9)에서 9타석 전 같은 타순 선수와 다른 타자가 들어오고, 그 선수가 경기에서 처음 나타난 것이
             타석일 때(수비에 먼저 나온 적이 없음).
  · 대주자 : 직전 타자가 출루(안타·볼넷·사구·실책 등)했는데 다음 타석 시작 때 그가 누상에 없고 처음 보는 선수가 누상에 있을 때.
             (연장 10회 이후 승부치기 주자는 제외)
  · 대수비 : 같은 팀의 다음 수비 이닝에서 포지션(C~RF) 선수가 바뀌었고, 새 선수가 그 경기에서 타석·수비 모두 처음일 때.
             (이미 나온 선수끼리의 위치 이동, 대타가 그대로 수비에 남는 경우는 판단에서 제외)

앱의 신호를 같은 정의로 옮김 (대안 선수 = '벤치'는 명단을 알 수 없어, 그 팀이 그 경기 이후에 처음 나타나는 선수들로 대신함)
  · 대타   : 5회 이상 & 상황 중요도(공격) ≥ 10 & 벤치 최고 타자 − 현재 타자 예상 xwOBA > 0.02
  · 대주자 : 1루·2루 주자의 sprint speed 보다 3ft/s 이상 빠른 벤치 선수가 있음
  · 대수비 : 상황 중요도(수비) ≥ 5 & 해당 포지션에서 벤치 선수의 수비 계수가 현재 선수보다 0.02 이상 좋음

주의 (결과를 읽을 때)
  · 벤치를 '이후에 실제로 나온 선수'로 정했기 때문에 실제로 교체한 경우에는 교체 선수 본인이 벤치에 들어 있습니다(정밀도가 부풀려짐).
    그래서 '교체 선수를 벤치에서 뺀 값(보수적)'을 같이 냅니다. 실제 정밀도는 두 값 사이입니다.
  · 이 백테스트는 "감독이 바꾼 순간을 앱이 얼마나 짚는가"이지 "바꾼 것이 옳았는가"가 아닙니다. 부상 교체 등도 섞여 있습니다.

    python 32_backtest_substitutions.py
입력: statcast_raw_*.parquet, ../data/sprint_speed.csv, ../data/fielder_defense.csv     산출물: backtest_substitutions.csv (참고용)
"""
import importlib
import os
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, TARGET
from leverage_table import MODE as LEV_MODE, lev_score, is_top

LEV = importlib.import_module("30_backtest_pitching_change")      # leverage / auc 재사용
leverage_def, auc = LEV.leverage, LEV.auc

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
POS = {2: "C", 3: "1B", 4: "2B", 5: "3B", 6: "SS", 7: "LF", 8: "CF", 9: "RF"}
REACH = {"single", "double", "triple", "walk", "intent_walk", "hit_by_pitch", "field_error", "catcher_interf", "fielders_choice"}
PH_GAIN, PR_GAP, DEF_GAP = 0.02, 3.0, 0.02   # 앱 값. 격자 비교는 [2]·[3] 안에서 따로 함


def leverage_off(inning, diff, outs, b1, b2, b3, rate_gap, top=None, lead=None):
    """상황 중요도(공격 모드). 기본은 앱과 같은 LI 표 기준(top: 초 여부, lead: 공격 팀 기준 앞선 점수 — 부호 있음).
    LEV_MODE=old 이면 예전 합산 점수(App.jsx leverage() 공격 모드 이식, 주자 발 빠름 항목 제외)."""
    if LEV_MODE != "old" and top is not None and lead is not None:
        return lev_score(inning, top, outs, b1, b2, b3, -lead if top else lead)   # 초에는 원정이 공격 → 홈−원정 = −lead
    s = 0
    s += 3 if inning >= 9 else 2 if inning >= 7 else 1 if inning >= 5 else 0
    if inning >= 3:
        s += 3 if diff <= 1 else 2 if diff <= 2 else 1 if diff <= 4 else 0
    s += 2 - outs
    s += 1 * b1 + 2 * b2 + 3 * b3
    if outs == 2:
        s += 1
    if rate_gap is not None and not np.isnan(rate_gap):
        s += 1 if rate_gap >= 0.03 else -1 if rate_gap <= -0.03 else 0
    return max(0, s)


def load_side_tables():
    spd, fdef = {}, {}
    p = os.path.join(DATA, "sprint_speed.csv")
    if os.path.exists(p):
        t = pd.read_csv(p)
        spd = dict(zip(t["mlbam_id"].astype(int), t["sprint_speed"].astype(float)))
    p = os.path.join(DATA, "fielder_defense.csv")
    if os.path.exists(p):
        t = pd.read_csv(p)
        fdef = {(int(a), b): float(c) for a, b, c in zip(t["mlbam_id"], t["position"], t["factor"])}
    return spd, fdef


def build_pa(test):
    """타석 단위: 첫 투구 시점의 상태(루 위 선수 ID, 수비수 ID, 점수) + 마지막 투구의 결과"""
    keys = ["game_pk", "at_bat_number"]
    num = ["on_1b", "on_2b", "on_3b"] + [f"fielder_{i}" for i in range(2, 10)]
    t = test.copy()
    for c in num:
        if c in t.columns:
            t[c] = pd.to_numeric(t[c], errors="coerce").astype("float64")
    g = t.groupby(keys, sort=False)
    first = g.head(1).set_index(keys)
    last = g.tail(1).set_index(keys).reindex(first.index)
    pa = pd.DataFrame(index=first.index)
    for c in ("game_date", "inning", "inning_topbot", "batting_team", "fielding_team", "outs_when_up", "batter", "pitcher"):
        pa[c] = first[c].values
    for c in num:
        pa[c] = first[c].values if c in first.columns else np.nan
    if "fld_score" in first.columns and "bat_score" in first.columns:
        pa["diff_bat"] = (first["bat_score"] - first["fld_score"]).values
    else:
        hb = first["bat_home"].values == 1
        pa["diff_bat"] = np.where(hb, first["home_score"] - first["away_score"], first["away_score"] - first["home_score"]).astype(float)
    pa["events"] = last["events"].values
    pa["batter"] = last["batter"].values
    return pa.reset_index().sort_values(["game_pk", "at_bat_number"]).reset_index(drop=True)


def shrunk_rates(hist, lg, k=100):
    w = hist["season_weight"]
    s = (hist[TARGET] * w).groupby(hist["batter"]).sum() / w.groupby(hist["batter"]).sum()
    n = hist.groupby("batter").size()
    return (lg + (s - lg) * n / (n + k)).to_dict()


def evaluate(name, rows, rule_col, out_rows, flag_cols=None):
    """rows: DataFrame(label, 여러 신호 열). rule_col 이 True 인 행이 앱이 '고려하라'고 띄우는 경우"""
    d = rows
    y = d["label"].values.astype(bool)
    if y.sum() == 0:
        print(f"  {name}: 실제 교체가 없어 평가 생략")
        return
    base = y.mean()
    f = d[rule_col].values.astype(bool)
    prec = y[f].mean() if f.sum() else np.nan
    rec = f[y].mean() if y.sum() else np.nan
    print(f"  {name} ({rule_col}): 판단 {len(d):,} · 실제 교체 {y.sum():,}회 ({base:.2%}) · 앱 신호 {f.mean():.1%} 발동 / "
          f"정밀도 {prec:.1%} (리프트 {prec / base if base else np.nan:.2f}x) / 재현율 {rec:.1%}")
    out_rows.append(dict(대상=name, 기준=rule_col, 판단=len(d), 교체=int(y.sum()), 기준교체율=base, 발동비율=f.mean(), 정밀도=prec, 재현율=rec))


def run():
    pitch, pa_f = load_pa()
    _, c2 = period_cuts(pa_f)
    hist = pa_f[pa_f["game_date"] < c2]
    lg = float((hist[TARGET] * hist["season_weight"]).sum() / hist["season_weight"].sum())
    rate = shrunk_rates(hist, lg)
    spd, fdef = load_side_tables()
    test = pitch[pitch["game_date"] >= c2]
    has_fielders = all(f"fielder_{i}" in test.columns for i in range(2, 10))
    has_runners = all(c in test.columns for c in ("on_1b", "on_2b", "on_3b"))
    pa = build_pa(test)
    print(f"평가 구간 P3 (~{pd.Timestamp(c2).date()} 이후): 경기 {pa['game_pk'].nunique():,} · 타석 {len(pa):,} · 수비수 열 {'있음' if has_fielders else '없음'} · 주자 열 {'있음' if has_runners else '없음'}")
    print(f"  보조 표: sprint speed {len(spd):,}명 · 수비 계수 {len(fdef):,}건")

    ph_rows, pr_rows, df_rows = [], [], []
    fcols = [f"fielder_{i}" for i in range(2, 10)]
    for _, g in pa.groupby("game_pk", sort=False):
        g = g.sort_values("at_bat_number")
        for team in pd.unique(g["batting_team"]):
            bat = g[g["batting_team"] == team]
            dfn = g[g["fielding_team"] == team]
            # 팀이 경기에서 처음 나타난 타석 번호 (타석 또는 수비), 투수는 따로
            first_seen = {}
            for ab, b in zip(bat["at_bat_number"].values, bat["batter"].values):
                first_seen.setdefault(int(b), int(ab))
            pitchers = set(int(x) for x in dfn["pitcher"].dropna().values)
            if has_fielders:
                fa = dfn[["at_bat_number"] + fcols].values
                for row in fa:
                    ab = int(row[0])
                    for v in row[1:]:
                        if not np.isnan(v):
                            iv = int(v)
                            if iv not in first_seen or first_seen[iv] > ab:
                                first_seen[iv] = ab
            seen_sorted = sorted((ab, pid) for pid, ab in first_seen.items() if pid not in pitchers)

            def bench_at(ab, exclude=None):
                return [pid for a, pid in seen_sorted if a >= ab and pid != exclude]

            # ---- 대타 ----
            ab_arr = bat["at_bat_number"].values; b_arr = bat["batter"].values.astype(int)
            inn = bat["inning"].values; outs = bat["outs_when_up"].values; diff = bat["diff_bat"].values; tb = bat["inning_topbot"].values
            b1 = bat["on_1b"].notna().values.astype(int); b2 = bat["on_2b"].notna().values.astype(int); b3 = bat["on_3b"].notna().values.astype(int)
            for i in range(9, len(bat)):
                cur = int(b_arr[i - 9]); nb = int(b_arr[i])
                is_ph = nb != cur and first_seen.get(nb) == int(ab_arr[i])
                if nb != cur and not is_ph:
                    continue                      # 수비로 먼저 나온 선수가 타석에 들어온 경우 등: 판단에서 제외
                cr = rate.get(cur, lg)
                bench = [p for p in bench_at(int(ab_arr[i]))]
                br = [rate.get(p, lg) for p in bench]
                gain = (max(br) - cr) if br else np.nan
                br_ex = [rate.get(p, lg) for p in bench if not (is_ph and p == nb)]
                gain_ex = (max(br_ex) - cr) if br_ex else np.nan
                lev = leverage_off(int(inn[i]), abs(diff[i]), int(outs[i]), b1[i], b2[i], b3[i], cr - lg, is_top(tb[i]), float(diff[i]))
                ph_rows.append(dict(label=int(is_ph), inning=int(inn[i]), lev=lev, diff=abs(diff[i]), outs=int(outs[i]), cur_gap=cr - lg,
                                    gain=gain, gain_ex=gain_ex, risp=int(b2[i] or b3[i])))
            # ---- 대주자 ----
            if has_runners:
                gg = g.reset_index(drop=True)
                idx_team = np.where(gg["batting_team"].values == team)[0]
                for j in idx_team:
                    if j == 0:
                        continue
                    prev = gg.iloc[j - 1]; now = gg.iloc[j]
                    if prev["batting_team"] != team or prev["inning"] != now["inning"] or prev["inning_topbot"] != now["inning_topbot"]:
                        continue
                    if now["inning"] >= 10 or prev["events"] not in REACH:
                        continue
                    pb = int(prev["batter"])
                    r_prev = {int(prev[c]) for c in ("on_1b", "on_2b", "on_3b") if not np.isnan(prev[c])}
                    occ = {1: now["on_1b"], 2: now["on_2b"], 3: now["on_3b"]}
                    r_now = {int(v) for v in occ.values() if not np.isnan(v)}
                    new = [(bse, int(v)) for bse, v in occ.items() if not np.isnan(v) and int(v) not in r_prev and int(v) != pb]
                    if pb in r_now:
                        bse = [k for k, v in occ.items() if not np.isnan(v) and int(v) == pb][0]; is_pr = 0
                    elif len(new) == 1:
                        bse = new[0][0]; is_pr = 1
                    else:
                        continue
                    if bse not in (1, 2):
                        continue
                    ab_now = int(now["at_bat_number"])
                    sp_cur = spd.get(pb)
                    bench = bench_at(ab_now)
                    def fast(bn):
                        return sp_cur is not None and any(spd.get(p) is not None and spd[p] > sp_cur + PR_GAP for p in bn)
                    ex = new[0][1] if is_pr else None
                    def best_gap(bn):
                        sp = [spd[p] for p in bn if spd.get(p) is not None]
                        return (max(sp) - sp_cur) if (sp and sp_cur is not None) else np.nan
                    pr_rows.append(dict(label=is_pr, inning=int(now["inning"]), diff=abs(now["diff_bat"]), outs=int(now["outs_when_up"]), base=bse,
                                        trailing_close=int(-2 <= now["diff_bat"] <= 0), spd=sp_cur if sp_cur is not None else np.nan,
                                        fast=int(fast(bench)), fast_ex=int(fast([p for p in bench if p != ex])),
                                        gap=best_gap(bench), gap_ex=best_gap([p for p in bench if p != ex]),
                                        lev=leverage_off(int(now["inning"]), abs(now["diff_bat"]), int(now["outs_when_up"]), int(not np.isnan(now["on_1b"])), int(not np.isnan(now["on_2b"])),
                                                         int(not np.isnan(now["on_3b"])), None, is_top(now["inning_topbot"]), float(now["diff_bat"]))))
            # ---- 대수비 ----
            if has_fielders and len(dfn):
                halves = dfn.groupby(["inning", "inning_topbot"], sort=False).head(1).sort_values("at_bat_number")
                H = halves.reset_index(drop=True)
                for t in range(len(H) - 1):
                    A = H.iloc[t + 1]
                    ab_A = int(A["at_bat_number"]); inn_A = int(A["inning"])
                    lead = -float(A["diff_bat"])           # 수비 팀 기준 앞선 점수
                    lev = leverage_def(inn_A, abs(lead), 0, 0, 0, 0, None, None, is_top(A["inning_topbot"]), lead)
                    bench_all = bench_at(ab_A)
                    for p in range(2, 10):
                        o = H.iloc[t][f"fielder_{p}"]; n = A[f"fielder_{p}"]
                        if np.isnan(o) or np.isnan(n):
                            continue
                        o, n = int(o), int(n)
                        if n != o and first_seen.get(n, 10**9) < ab_A:
                            continue                  # 이미 나온 선수의 위치 이동 / 대타가 수비에 남음: 판단 제외
                        label = int(n != o)
                        cf = fdef.get((o, POS[p]))
                        def improve(bn):
                            best = np.nan
                            for q in bn:
                                f = fdef.get((q, POS[p]))
                                if f is None:
                                    continue
                                v = 9.0 if cf is None else (cf - f)
                                best = v if np.isnan(best) else max(best, v)
                            return best
                        def better(bn):
                            for q in bn:
                                f = fdef.get((q, POS[p]))
                                if f is not None and (cf is None or f < cf - DEF_GAP):
                                    return True
                            return False
                        df_rows.append(dict(label=label, inning=inn_A, lead=lead, diff=abs(lead), lev=lev, pos=POS[p],
                                            better=int(better(bench_all)), better_ex=int(better([q for q in bench_all if not (label and q == n)])),
                                            imp=improve(bench_all), imp_ex=improve([q for q in bench_all if not (label and q == n)])))
    out_rows = []
    # ====== 대타 ======
    ph = pd.DataFrame(ph_rows)
    print("\n[1] 대타 (판단 = 9타석 이후의 각 타석, 타순 선수 기준)")
    if len(ph):
        for tag, gcol in (("교체 선수 포함 벤치", "gain"), ("교체 선수 제외 벤치(보수적)", "gain_ex")):
            ph["rule"] = (ph["inning"] >= 5) & (ph["lev"] >= 8) & (ph[gcol] > PH_GAIN)
            ph["rule_nogain"] = (ph["inning"] >= 5) & (ph["lev"] >= 8)
            print(f"  -- {tag}")
            evaluate("대타", ph, "rule", out_rows)
        evaluate("대타(벤치 조건 없이 이닝·중요도만)", ph, "rule_nogain", out_rows)
        print("  대타 기준값 비교 (교체 선수 제외 벤치, 이닝 ≥ 5) — 발동 / 정밀도 / 리프트 / 재현율")
        base = ph["label"].mean()
        for lev_min in (6, 8, 10, 12):
            for g_min in (0.0, 0.01, 0.02, 0.03):
                f = ((ph["inning"] >= 5) & (ph["lev"] >= lev_min) & (ph["gain_ex"] > g_min)).values
                y = ph["label"].values.astype(bool)
                pr_ = y[f].mean() if f.sum() else np.nan
                rc = f[y].mean()
                print(f"    중요도≥{lev_min:<2} 이득>{g_min:.2f}: 발동 {f.mean():5.1%} · 정밀도 {pr_:5.1%} · 리프트 {pr_ / base if base else np.nan:4.2f}x · 재현율 {rc:5.1%}")
                out_rows.append(dict(대상="대타 기준값", 기준=f"lev>={lev_min} gain_ex>{g_min}", 발동비율=f.mean(), 정밀도=pr_, 재현율=rc))
        print("  신호별 단독 AUC (0.5=무관):")
        for nm, sc in (("이닝", ph["inning"]), ("상황 중요도", ph["lev"]), ("점수차 작을수록", -ph["diff"]), ("현재 타자 약할수록", -ph["cur_gap"]),
                       ("벤치 이득(교체 선수 제외)", ph["gain_ex"].fillna(-1)), ("득점권 주자", ph["risp"])):
            a = auc(sc.values, ph["label"].values)
            print(f"    {nm}: {a:.3f}"); out_rows.append(dict(대상="AUC 대타 " + nm, AUC=a))
        t = ph.groupby(pd.cut(ph["inning"], [0, 4, 6, 7, 8, 9, 99], labels=["≤4", "5-6", "7", "8", "9", "연장"]), observed=True)["label"].agg(["size", "mean"])
        print("  이닝별 대타율:"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    # ====== 대주자 ======
    pr = pd.DataFrame(pr_rows)
    print("\n[2] 대주자 (판단 = 타자가 1·2루에 출루한 직후)")
    if len(pr):
        for tag, col in (("교체 선수 포함 벤치", "fast"), ("교체 선수 제외 벤치(보수적)", "fast_ex")):
            print(f"  -- {tag}")
            evaluate("대주자", pr, col, out_rows)
        pr["late_close"] = ((pr["inning"] >= 7) & (pr["diff"] <= 2)).astype(int)
        evaluate("대주자(7회 이후 2점차 이내)", pr, "late_close", out_rows)
        pr["late_close_fast_ex"] = pr["late_close"] * pr["fast_ex"]
        evaluate("대주자(7회 이후 2점차 이내 & 빠른 벤치, 보수적)", pr, "late_close_fast_ex", out_rows)
        print("  대주자 속도 격차 기준(PR_GAP, 앱 3ft/s) 비교 — 교체 선수 제외 벤치(보수적) · 조건: 벤치 최고 속도 − 현재 주자 속도 > 기준")
        base_pr = pr["label"].mean(); ypr = pr["label"].values.astype(bool)
        for gmin in (0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
            f = (pr["gap_ex"] > gmin).fillna(False).values
            pr_ = ypr[f].mean() if f.sum() else np.nan
            print(f"    격차>{gmin:.1f}ft/s: 발동 {f.mean():5.1%} · 정밀도 {pr_:5.1%} · 리프트 {pr_ / base_pr:4.2f}x · 재현율 {f[ypr].mean():5.1%}" + ("  ← 앱" if gmin == 3.0 else ""))
            out_rows.append(dict(대상="대주자 격차 기준값", 기준=f"gap_ex>{gmin}", 발동비율=f.mean(), 정밀도=pr_, 재현율=f[ypr].mean()))
        print("  후반·접전(7회 이후 2점차 이내)에 한정했을 때 같은 격자:")
        lc = (pr["late_close"] == 1).values
        for gmin in (1.0, 2.0, 3.0, 4.0):
            f = ((pr["gap_ex"] > gmin).fillna(False).values) & lc
            pr_ = ypr[f].mean() if f.sum() else np.nan
            print(f"    격차>{gmin:.1f}ft/s: 발동 {f.mean():5.1%} · 정밀도 {pr_:5.1%} · 리프트(전체 기준) {pr_ / base_pr:4.2f}x · 재현율 {f[ypr].mean():5.1%}")
        print("  대주자 '추천 10점 / 고려 8점' 경계 확인 — 후반 접전 게이트 안에서 상황 중요도 점수 구간별 실제 대주자율 (95% 구간은 Wilson)")
        def wilson(k, n_, z=1.96):
            if n_ == 0: return (np.nan, np.nan)
            ph_ = k / n_; den = 1 + z * z / n_
            c = (ph_ + z * z / (2 * n_)) / den; h = z * np.sqrt(ph_ * (1 - ph_) / n_ + z * z / (4 * n_ * n_)) / den
            return (c - h, c + h)
        for tag, sub in (("게이트만", pr[pr["late_close"] == 1]), ("게이트 + 속도 격차>3(교체 선수 제외 벤치)", pr[(pr["late_close"] == 1) & (pr["gap_ex"] > 3.0)])):
            print(f"    -- {tag}: 판단 {len(sub):,} · 교체 {int(sub['label'].sum())}")
            for lab, lo, hi in (("<6", -1, 5), ("6~7", 6, 7), ("8~9", 8, 9), ("10~11", 10, 11), ("12+", 12, 99)):
                g = sub[(sub["lev"] >= lo) & (sub["lev"] <= hi)]
                k_ = int(g["label"].sum()); lo_, hi_ = wilson(k_, len(g))
                print(f"       중요도 {lab:<6}: 판단 {len(g):>6,} · 교체 {k_:>4} · 교체율 {k_ / len(g) if len(g) else float('nan'):6.1%}  (95% {lo_:5.1%}~{hi_:5.1%})")
            for thr in (8, 10):
                a_ = sub[sub["lev"] >= thr]; b_ = sub[sub["lev"] < thr]
                ra = a_["label"].mean() if len(a_) else np.nan; rb = b_["label"].mean() if len(b_) else np.nan
                print(f"       중요도 ≥{thr} 교체율 {ra:6.1%} (n={len(a_):,}) vs 미만 {rb:6.1%} (n={len(b_):,})")
        print("  주자 속도 구간별 대주자율 (현재 주자가 느릴수록 높아야 정상):")
        t = pr.groupby(pd.cut(pr["spd"], [0, 25, 26.5, 27.5, 28.5, 40]), observed=True)["label"].agg(["size", "mean"])
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        print("  신호별 단독 AUC:")
        for nm, sc in (("이닝", pr["inning"]), ("점수차 작을수록", -pr["diff"]), ("주자 느릴수록", -pr["spd"].fillna(pr["spd"].median() if pr["spd"].notna().any() else 0)),
                       ("아웃 많을수록", pr["outs"]), ("2루 주자", (pr["base"] == 2).astype(int))):
            a = auc(sc.values, pr["label"].values)
            print(f"    {nm}: {a:.3f}"); out_rows.append(dict(대상="AUC 대주자 " + nm, AUC=a))
        t = pr.groupby(pd.cut(pr["inning"], [0, 4, 6, 7, 8, 9, 99], labels=["≤4", "5-6", "7", "8", "9", "연장"]), observed=True)["label"].agg(["size", "mean"])
        print("  이닝별 대주자율:"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    # ====== 대수비 ======
    dd = pd.DataFrame(df_rows)
    print("\n[3] 대수비 (판단 = 수비 이닝 시작 전, 포지션별 (C~RF))")
    if len(dd):
        for tag, col in (("교체 선수 포함 벤치", "better"), ("교체 선수 제외 벤치(보수적)", "better_ex")):
            dd["rule"] = (dd["lev"] >= 5) & (dd[col] == 1)
            print(f"  -- {tag}")
            evaluate("대수비", dd, "rule", out_rows)
            dd["rule_rec"] = (dd["lev"] >= 10) & (dd[col] == 1)
            evaluate("대수비(추천 기준: 중요도≥10)", dd, "rule_rec", out_rows)
        dd["rule_lev"] = dd["lev"] >= 5
        evaluate("대수비(상황 중요도만)", dd, "rule_lev", out_rows)
        dd["late_lead"] = ((dd["inning"] >= 7) & (dd["lead"] > 0) & (dd["lead"] <= 3)).astype(int)
        evaluate("대수비(7회 이후 1~3점 앞선 경기)", dd, "late_lead", out_rows)
        dd["late_lead_better_ex"] = dd["late_lead"] * dd["better_ex"]
        evaluate("대수비(7회 이후 1~3점 앞선 경기 & 수비 우위 벤치, 보수적)", dd, "late_lead_better_ex", out_rows)
        print("  대수비 수비 계수 개선폭 기준(DEF_GAP, 앱 0.02)·상황 중요도 문턱 비교 — 교체 선수 제외 벤치(보수적)")
        base_dd = dd["label"].mean(); ydd = dd["label"].values.astype(bool)
        for lev_min in (5, 8, 10):
            for gmin in (0.0, 0.01, 0.02, 0.03, 0.05):
                f = ((dd["lev"] >= lev_min) & (dd["imp_ex"] > gmin)).fillna(False).values
                pr_ = ydd[f].mean() if f.sum() else np.nan
                mark = "  ← 앱(대수비 고려)" if (lev_min, gmin) == (5, 0.02) else ("  ← 앱(대수비 추천)" if (lev_min, gmin) == (10, 0.02) else "")
                print(f"    중요도≥{lev_min:<2} 개선>{gmin:.2f}: 발동 {f.mean():5.1%} · 정밀도 {pr_:5.1%} · 리프트 {pr_ / base_dd:4.2f}x · 재현율 {f[ydd].mean():5.1%}{mark}")
                out_rows.append(dict(대상="대수비 기준값", 기준=f"lev>={lev_min} imp_ex>{gmin}", 발동비율=f.mean(), 정밀도=pr_, 재현율=f[ydd].mean()))
        print("  대수비 '고려 10점' 경계 확인 — 후반 리드 게이트(7회 이후 1~3점 앞) 안에서 상황 중요도 점수 구간별 실제 대수비율 (이닝 시작 시점 기준 점수)")
        sub = dd[dd["late_lead"] == 1]
        for lab, lo, hi in (("<6", -1, 5), ("6~7", 6, 7), ("8~9", 8, 9), ("10~11", 10, 11), ("12+", 12, 99)):
            g = sub[(sub["lev"] >= lo) & (sub["lev"] <= hi)]
            k_ = int(g["label"].sum())
            print(f"    중요도 {lab:<6}: 판단 {len(g):>6,} · 교체 {k_:>4} · 교체율 {k_ / len(g) if len(g) else float('nan'):6.1%}")
        a_ = sub[sub["lev"] >= 10]; b_ = sub[sub["lev"] < 10]
        print(f"    중요도 ≥10 교체율 {a_['label'].mean():6.1%} (n={len(a_):,}) vs 미만 {b_['label'].mean():6.1%} (n={len(b_):,})")
        print("  수비 계수 개선폭 구간별 대수비율 (개선폭이 클수록 높아야 정상; 개선폭은 벤치 최선 − 현재 선수, 음수는 벤치가 더 못함):")
        t = dd.groupby(pd.cut(dd["imp_ex"], [-9, -0.02, 0, 0.02, 0.05, 0.1, 99]), observed=True)["label"].agg(["size", "mean"])
        print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        print("  신호별 단독 AUC:")
        for nm, sc in (("이닝", dd["inning"]), ("점수차 작을수록", -dd["diff"]), ("앞서고 있을수록", dd["lead"]), ("상황 중요도", dd["lev"]),
                       ("벤치 수비 우위(교체 선수 제외)", dd["better_ex"])):
            a = auc(sc.values, dd["label"].values)
            print(f"    {nm}: {a:.3f}"); out_rows.append(dict(대상="AUC 대수비 " + nm, AUC=a))
        t = dd.groupby(pd.cut(dd["inning"], [0, 6, 7, 8, 9, 99], labels=["≤6", "7", "8", "9", "연장"]), observed=True)["label"].agg(["size", "mean"])
        print("  이닝별 대수비율 (포지션당 한 판단):"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        t = dd[dd["inning"] >= 7].groupby(pd.cut(dd[dd["inning"] >= 7]["lead"], [-99, -2, 0, 1, 3, 99], labels=["2점+ 뒤짐", "0~1 뒤짐", "1점 앞", "2~3점 앞", "4점+ 앞"]), observed=True)["label"].agg(["size", "mean"])
        print("  7회 이후 점수 상황별 대수비율:"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
        t = dd.groupby("pos")["label"].agg(["size", "mean"])
        print("  포지션별 대수비율:"); print(t.to_string(float_format=lambda v: f"{v:.3f}"))
    pd.DataFrame(out_rows).to_csv("backtest_substitutions.csv", index=False, encoding="utf-8-sig")
    print("\n  -> backtest_substitutions.csv 에도 저장")


if __name__ == "__main__":
    run()
