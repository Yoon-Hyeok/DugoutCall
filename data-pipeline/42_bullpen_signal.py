"""
불펜 교체 신호 후보 탐색 (앱 규칙은 바꾸지 않고, 후보 신호가 실제 교체를 더 잘 설명하는지만 확인)
------------------------------------------------------------
배경: 41번 결과에서 불펜 규칙은 리프트 1.3~1.5배로 약하다(선발은 7.5배). 앱의 불펜 조건은 '투구수 20구 이상' 또는 'LI 8 이상' 뿐이다.
30번의 판단 시점 표(각 타석 직전, 내려갈 투수가 불펜인 경우)에 아래 후보 신호를 더해 비교한다.

후보 신호
  new_inning   이번 타석이 새 이닝의 첫 타석 (이닝 경계에서 교체가 몰리는지)
  prev_reached 직전 타석에서 내려갈 투수가 출루를 허용(안타·볼넷·사구·실책 등)
  inn_bf       이번 이닝에 수비 팀이 지금까지 상대한 타자 수 (이닝 중 교체가 없으면 곧 내려갈 투수가 상대한 수와 같다)
  inn_runs     이번 이닝에 수비 팀이 지금까지 내준 점수
  bf           이번 등판에서 상대한 타자 수 (투구수와 별개의 길이)
  same_hand    내려갈 투수의 투구손과 다음 타자의 타석 방향이 같음 (좌투-좌타 등)
  save_sit     9회 이후 수비 팀이 1~3점 앞섬 (마무리 상황)
  late_close   7회 이후 점수차 ≤ 2 (후반 접전)

출력: [1] 신호별 단독 교체율  [2] 단독 AUC  [3] 로지스틱 회귀(현재 규칙 변수 vs +후보)  [4] 규칙 후보별 검토비율·정밀도·리프트·재현율
※ 이 백테스트는 '감독이 교체한 순간을 맞히는가'이지 '교체가 옳은가'가 아니다. 부상·마무리 투입 등은 원래 못 잡는다.

실행:  python 42_bullpen_signal.py     (statcast_raw_*.parquet 필요)
"""
import importlib
import numpy as np
import pandas as pd

REACH = {"single", "double", "triple", "home_run", "walk", "hit_by_pitch", "intent_walk", "field_error",
         "catcher_interf", "fielders_choice", "fielders_choice_out"}
APP_HIGH_RP, APP_LEV = 20, 8


def auc(score, y):
    r = pd.Series(score).rank().values
    n1, n0 = y.sum(), len(y) - y.sum()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 > 0 and n0 > 0 else np.nan


def extras(ev):
    """30번 decision_rows 와 같은 순서(그룹 순회, i>0)로 후보 신호를 만든다.
    ev 필수 열: game_pk, fielding_team, pitcher, inning, top, outs, diff_def, event(결과), p_throws, stand"""
    rows = []
    for _, g in ev.groupby(["game_pk", "fielding_team"], sort=False):
        pit = g["pitcher"].values; inn = g["inning"].values; top = g["top"].values
        diff = g["diff_def"].values; evn = g["event"].values
        thr = g["p_throws"].values; std = g["stand"].values
        bf = {}; inn_bf = 0; inn_start_diff = diff[0]
        for i in range(len(g)):
            if i > 0 and (inn[i] != inn[i - 1] or top[i] != top[i - 1]):
                inn_bf = 0; inn_start_diff = diff[i]
            if i > 0:
                out = pit[i - 1]
                new_inn = bool(inn[i] != inn[i - 1] or top[i] != top[i - 1])
                # 내려갈 투수의 이번 이닝 상대 타자 수·실점: 이닝이 바뀌면 0(이닝 종료 후)
                ib = 0 if new_inn else inn_bf
                ir = 0.0 if new_inn else max(0.0, float(inn_start_diff - diff[i]))
                rows.append(dict(
                    new_inning=int(new_inn),
                    prev_reached=int(str(evn[i - 1]) in REACH),
                    inn_bf=ib, inn_runs=ir, bf=bf.get(out, 0),
                    same_hand=int(thr[i - 1] == std[i]) if (pd.notna(thr[i - 1]) and pd.notna(std[i])) else 0,
                    save_sit=int(inn[i] >= 9 and 1 <= diff[i] <= 3),
                    late_close=int(inn[i] >= 7 and abs(diff[i]) <= 2)))
            inn_bf += 1
            bf[pit[i]] = bf.get(pit[i], 0) + 1
    return pd.DataFrame(rows)


def stats(f, y):
    p = y[f].mean() if f.sum() else np.nan
    return f.mean(), p, (p / y.mean() if f.sum() else np.nan), (f[y == 1].mean() if (y == 1).sum() else np.nan)


def report(rp):
    y = rp["pulled"].values
    print(f"\n불펜 판단 시점 {len(rp):,}개, 실제 교체율 {y.mean():.1%}")
    SIG = [("새 이닝 첫 타석", rp["new_inning"] == 1), ("직전 타석 출루 허용", rp["prev_reached"] == 1),
           ("이닝 내 2명 이상 상대", rp["inn_bf"] >= 2), ("이번 이닝 실점 ≥1", rp["inn_runs"] >= 1),
           ("등판 중 상대 타자 ≥4명", rp["bf"] >= 4), ("투구손=타석 방향 동일", rp["same_hand"] == 1),
           ("9회+ 세이브 상황", rp["save_sit"] == 1), ("7회+ 접전(≤2점)", rp["late_close"] == 1),
           ("투구수 ≥20 (앱)", rp["pitches"] >= APP_HIGH_RP), ("LI ≥8 (앱)", rp["lev"] >= APP_LEV)]
    print("\n[1] 신호별 단독 발동 시 교체율 (발동 비율 / 발동 시 / 미발동 시 / 리프트)")
    for nm, m in SIG:
        m = np.asarray(m)
        if m.sum() == 0 or (~m).sum() == 0:
            print(f"  {nm}: 표본 부족"); continue
        print(f"  {nm}: {m.mean():5.1%} / {y[m].mean():5.1%} / {y[~m].mean():5.1%} / {y[m].mean() / y.mean():.2f}x")
    print("\n  이닝 경계 vs 이닝 중간 (새 이닝 첫 타석이냐 아니냐 × 투구수 구간)")
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 999)):
        mm = ((rp["pitches"] >= lo) & (rp["pitches"] < hi)).values
        a = mm & (rp["new_inning"].values == 1); b = mm & (rp["new_inning"].values == 0)
        fa = f"{y[a].mean():.1%} (n={a.sum():,})" if a.sum() else "-"
        fb = f"{y[b].mean():.1%} (n={b.sum():,})" if b.sum() else "-"
        print(f"    투구수 {lo}~{hi - 1 if hi < 999 else '+'}: 새 이닝 {fa} · 이닝 중간 {fb}")

    print("\n[2] 신호별 단독 AUC (0.5=무관)")
    cont = [("투구수", rp["pitches"]), ("LI", rp["lev"]), ("이닝", rp["inning"]), ("이닝 내 상대 타자 수", rp["inn_bf"]),
            ("이번 이닝 실점", rp["inn_runs"]), ("등판 중 상대 타자 수", rp["bf"])]
    for nm, s in cont:
        print(f"  {nm}: {auc(np.asarray(s, float), y):.3f}")
    for nm, m in SIG[:2] + SIG[5:8]:
        print(f"  {nm}: {auc(np.asarray(m, float), y):.3f}")

    print("\n[3] 로지스틱 회귀 — 날짜순 앞 2/3 학습, 뒤 1/3 AUC (표준화 계수; 양수 = 교체 가능성↑)")
    try:
        from sklearn.linear_model import LogisticRegression
    except Exception as e:
        print("  sklearn 없음:", e); return
    r = rp.sort_values("date").reset_index(drop=True)
    cut = int(len(r) * 2 / 3)
    base = ["pitches", "lev", "inning"]
    newf = ["new_inning", "prev_reached", "inn_bf", "inn_runs", "bf", "same_hand", "save_sit", "late_close"]

    def fit(feats):
        X = r[feats].astype(float).values
        mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9
        Z = (X - mu) / sd
        m = LogisticRegression(max_iter=500).fit(Z[:cut], r["pulled"].values[:cut])
        pr = m.predict_proba(Z[cut:])[:, 1]
        return auc(pr, r["pulled"].values[cut:]), m.coef_[0]
    a0, c0 = fit(base)
    print(f"  현재 앱 변수(투구수·LI·이닝): AUC {a0:.3f} | " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(base, c0)))
    for nf in newf:
        a, c = fit(base + [nf])
        print(f"  + {nf:<13}: AUC {a:.3f} (Δ{a - a0:+.3f}) · 계수 {c[-1]:+.2f}")
    a1, c1 = fit(base + newf)
    print(f"  + 후보 전부     : AUC {a1:.3f} (Δ{a1 - a0:+.3f}) | " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(base + newf, c1)))

    print("\n[4] 규칙 후보별 검토비율 / 정밀도 / 리프트 / 재현율 (이닝 ≥3, 대안 차이 조건은 충족한다고 가정)")
    inn3 = (rp["inning"] >= 3).values
    P = rp["pitches"].values; L = rp["lev"].values; N = rp["new_inning"].values == 1
    R = rp["prev_reached"].values == 1
    CANDS = [
        ("현재 앱: P≥20 또는 LI≥8", (P >= 20) | (L >= 8)),
        ("투구수 ≥25 또는 LI≥8", (P >= 25) | (L >= 8)),
        ("LI ≥8 만", L >= 8),
        ("새 이닝 & LI≥8", N & (L >= 8)),
        ("새 이닝 & P≥15", N & (P >= 15)),
        ("새 이닝 & (P≥15 또는 LI≥8)", N & ((P >= 15) | (L >= 8))),
        ("P≥20 & 새 이닝", N & (P >= 20)),
        ("P≥25 또는 (새 이닝 & LI≥8)", (P >= 25) | (N & (L >= 8))),
        ("P≥20 또는 직전 출루 & LI≥8", (P >= 20) | (R & (L >= 8))),
        ("(새 이닝 또는 직전 출루) & P≥15", (N | R) & (P >= 15)),
        ("(새 이닝 또는 직전 출루) & (P≥15 또는 LI≥8)", (N | R) & ((P >= 15) | (L >= 8))),
    ]
    print(f"    {'규칙':<42} 검토비율  정밀도  리프트  재현율")
    for nm, f in CANDS:
        f = f & inn3
        fr, p, lift, rec = stats(f, y)
        print(f"    {nm:<42} {fr:7.1%}  {p:6.1%}  {lift:5.2f}x  {rec:6.1%}")


def report_mid(rp):
    """[5] 이닝 중간(새 이닝 첫 타석 제외)만 따로: 어떤 상황에서 감독이 이닝 도중 불펜을 바꾸는가"""
    m = rp[rp["new_inning"] == 0].copy()
    y = m["pulled"].values
    print(f"\n[5] 이닝 중간만 — 판단 {len(m):,}개, 교체율 {y.mean():.1%} (전체 불펜 교체의 {y.sum() / rp['pulled'].sum():.1%})")

    def band(title, col, bins, labels):
        c = pd.cut(m[col], bins=bins, labels=labels, right=False)
        g = m.groupby(c, observed=True)["pulled"].agg(["size", "mean"])
        print(f"  {title}: " + " · ".join(f"{k} {v['mean']:.1%}(n={int(v['size']):,})" for k, v in g.iterrows()))
    band("투구수", "pitches", [0, 10, 20, 30, 40, 999], ["0~9", "10~19", "20~29", "30~39", "40+"])
    band("아웃카운트", "outs", [0, 1, 2, 3], ["0아웃", "1아웃", "2아웃"])
    band("LI", "lev", [-99, 4, 8, 12, 16, 999], ["<4", "4~7", "8~11", "12~15", "16+"])
    band("이닝 내 상대 타자 수", "inn_bf", [1, 2, 3, 4, 99], ["1명", "2명", "3명", "4명+"])
    band("이번 이닝 실점", "inn_runs", [0, 1, 2, 3, 99], ["0점", "1점", "2점", "3점+"])
    nr = m["b1"] + m["b2"] + m["b3"]
    print("  주자 수: " + " · ".join(f"{k}명 {m.loc[nr == k, 'pulled'].mean():.1%}(n={int((nr == k).sum()):,})" for k in (0, 1, 2, 3) if (nr == k).sum() > 30))
    scor = ((m["b2"] + m["b3"]) > 0).values
    print(f"  득점권 주자 있음 {y[scor].mean():.1%}(n={scor.sum():,}) · 없음 {y[~scor].mean():.1%}(n={(~scor).sum():,})")
    for nm, mask in (("직전 타석 출루 허용", m["prev_reached"] == 1), ("투구손=타석 방향 동일", m["same_hand"] == 1),
                     ("9회+ 세이브 상황", m["save_sit"] == 1), ("7회+ 접전", m["late_close"] == 1)):
        mask = np.asarray(mask)
        if mask.sum() > 30 and (~mask).sum() > 30:
            print(f"  {nm}: 발동 {mask.mean():.1%} · 교체율 {y[mask].mean():.1%} / 미발동 {y[~mask].mean():.1%}")

    print("\n  단독 AUC (이닝 중간 안에서)")
    for nm, s_ in (("투구수", m["pitches"]), ("LI", m["lev"]), ("이닝", m["inning"]), ("아웃", m["outs"]), ("주자 수", nr),
                   ("이닝 내 상대 타자 수", m["inn_bf"]), ("이번 이닝 실점", m["inn_runs"]), ("직전 출루", m["prev_reached"]),
                   ("등판 중 상대 타자 수", m["bf"]), ("같은 손", m["same_hand"])):
        print(f"    {nm}: {auc(np.asarray(s_, float), y):.3f}")

    try:
        from sklearn.linear_model import LogisticRegression
    except Exception as e:
        print("  sklearn 없음:", e); return
    r = m.sort_values("date").reset_index(drop=True)
    r["nrun"] = r["b1"] + r["b2"] + r["b3"]
    cut = int(len(r) * 2 / 3)
    base = ["pitches", "lev", "inning"]
    cand = ["outs", "nrun", "inn_bf", "inn_runs", "prev_reached", "bf", "same_hand", "save_sit", "late_close"]

    def fit(feats):
        X = r[feats].astype(float).values
        mu, sd = X[:cut].mean(0), X[:cut].std(0) + 1e-9
        Z = (X - mu) / sd
        mdl = LogisticRegression(max_iter=500).fit(Z[:cut], r["pulled"].values[:cut])
        return auc(mdl.predict_proba(Z[cut:])[:, 1], r["pulled"].values[cut:]), mdl.coef_[0]
    a0, c0 = fit(base)
    print(f"\n  로지스틱(이닝 중간만, 앞 2/3 학습·뒤 1/3 AUC) 현재 앱 변수: AUC {a0:.3f} | " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(base, c0)))
    for nf in cand:
        a, c = fit(base + [nf])
        print(f"    + {nf:<13}: AUC {a:.3f} (Δ{a - a0:+.3f}) · 계수 {c[-1]:+.2f}")
    a1, c1 = fit(base + cand)
    print(f"    + 전부         : AUC {a1:.3f} (Δ{a1 - a0:+.3f}) | " + ", ".join(f"{f} {c:+.2f}" for f, c in zip(base + cand, c1)))

    print("\n  이닝 중간 규칙 후보 (이닝 ≥3; 검토비율은 이닝 중간 판단 중 비율 · 재현율은 이닝 중간 교체 중 비율)")
    inn3 = (m["inning"] >= 3).values
    P = m["pitches"].values; L = m["lev"].values; R = m["prev_reached"].values == 1
    RUN = m["inn_runs"].values; SC = scor
    C = [("현재 앱: P≥20 또는 LI≥8", (P >= 20) | (L >= 8)),
         ("P≥25 또는 LI≥8", (P >= 25) | (L >= 8)),
         ("P≥30 또는 LI≥8", (P >= 30) | (L >= 8)),
         ("LI≥8 만", L >= 8), ("LI≥12 만", L >= 12), ("LI≥16 만", L >= 16),
         ("P≥20 & LI≥8", (P >= 20) & (L >= 8)),
         ("P≥15 & 직전 출루", (P >= 15) & R),
         ("P≥20 & 직전 출루", (P >= 20) & R),
         ("직전 출루 & LI≥8", R & (L >= 8)),
         ("이번 이닝 실점≥1 & P≥15", (RUN >= 1) & (P >= 15)),
         ("득점권 주자 & P≥20", SC & (P >= 20)),
         ("득점권 주자 & LI≥8", SC & (L >= 8)),
         ("P≥20 & 직전 출루 & 득점권", (P >= 20) & R & SC)]
    print(f"    {'규칙':<28} 검토비율  정밀도  리프트  재현율")
    for nm, f in C:
        f = f & inn3
        fr, p, lift, rec = stats(f, y)
        print(f"    {nm:<28} {fr:7.1%}  {p:6.1%}  {lift:5.2f}x  {rec:6.1%}")


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def report_rules(rp):
    """[6] 앱에 실제 반영된 규칙(이전 vs 현재)의 합친 성능·안정성·경기당 발동 횟수. 대안 투수 xwOBA 조건은 복원 불가라 제외(상한)."""
    P = rp["pitches"].values; L = rp["lev"].values; N = rp["new_inning"].values == 1
    y = rp["pulled"].values; inn3 = (rp["inning"] >= 3).values
    old = ((P >= 20) | (L >= 8)) & inn3
    add = N & (P >= 15) & ~((P >= 20) | (L >= 8)) & inn3          # 이번에 새로 추가된 칸(15~19구, LI 8 미만, 새 이닝)
    new = old | add
    print("\n[6] 앱 반영 규칙 합친 성능 (이닝 ≥3, 대안 투수 조건 제외한 상한)")
    print(f"    {'규칙':<34} 검토비율  정밀도 [95% CI]      리프트  재현율")
    for nm, f in (("이전: P≥20 또는 LI≥8", old), ("현재: 이전 + 새 이닝 & P≥15", new), ("  └ 새로 추가된 칸만(15~19구·LI<8·새 이닝)", add)):
        fr, p, lift, rec = stats(f, y)
        lo, hi = wilson(int(y[f].sum()), int(f.sum()))
        print(f"    {nm:<42} {fr:6.1%}  {p:6.1%} [{lo:.1%}~{hi:.1%}]  {lift:5.2f}x  {rec:6.1%}")
    print("\n  구간별 (현재 규칙): 검토비율은 해당 구간 판단 중 비율, 재현율은 해당 구간 교체 중 비율")
    for nm, seg in (("새 이닝 첫 타석", N), ("이닝 도중", ~N)):
        yy = y[seg]; f = new[seg]; fo = old[seg]
        print(f"    {nm}: 이전 검토 {fo.mean():.1%} · 정밀도 {yy[fo].mean():.1%} · 재현율 {fo[yy == 1].mean():.1%}  →  현재 검토 {f.mean():.1%} · 정밀도 {yy[f].mean():.1%} · 재현율 {f[yy == 1].mean():.1%}")

    print("\n  시기별 안정성 (P3 를 날짜 중앙값으로 둘로 나눔): 리프트가 두 절반에서 비슷하면 안정적")
    med = rp["date"].median()
    for nm, h in (("앞 절반", (rp["date"] <= med).values), ("뒤 절반", (rp["date"] > med).values)):
        yy = y[h]
        so = stats(old[h], yy); sn = stats(new[h], yy)
        print(f"    {nm}: 이전 리프트 {so[2]:.2f}x · 재현율 {so[3]:.1%} / 현재 검토 {sn[0]:.1%} · 정밀도 {sn[1]:.1%} · 리프트 {sn[2]:.2f}x · 재현율 {sn[3]:.1%}")

    print("\n  경기당 발동 횟수 (대안 투수 조건 제외한 상한; 불펜이 마운드에 있는 타석 중 규칙을 통과한 타석 수)")
    g = rp.assign(old=old, new=new).groupby("game_pk")[["old", "new"]].sum()
    print(f"    경기당(양 팀 합계) 이전 {g['old'].mean():.1f}회 → 현재 {g['new'].mean():.1f}회 · 팀당 이전 {g['old'].mean() / 2:.1f}회 → 현재 {g['new'].mean() / 2:.1f}회")
    ni = rp.assign(f=add)
    print(f"    새로 추가된 칸이 경기당 늘리는 횟수: 양 팀 합계 {ni.groupby('game_pk')['f'].sum().mean():.2f}회")
    print("\n※ 대안 투수의 예상 xwOBA 가 기준 개선폭(0.01/0.02)을 넘어야 화면에 뜨므로 실제 발동 횟수는 위보다 적다. 그 조건은 당시 불펜 구성을 복원할 수 없어 검증하지 못했다.")
    print("※ 마무리 17구/중간계투 20구 구분은 쓰지 않고 20구로 통일해 계산했다(역할 정보가 판단 표에 없음).")


def main():
    from backtest_common import load_pa, period_cuts, TARGET
    M = importlib.import_module("30_backtest_pitching_change")
    TOP, T_LINE = M.TOP, M.T_LINE
    pitch, pa_f = load_pa()
    _, c2 = period_cuts(pa_f)
    hist = pa_f[pa_f["game_date"] < c2]; pit_hist = pitch[pitch["game_date"] < c2]
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    tables = TOP.build_tables(hist, pit_hist, spin_col)
    w_ = hist["season_weight"]
    base_x = ((hist[TARGET] * w_).groupby(hist["pitcher"]).sum() / w_.groupby(hist["pitcher"]).sum()).to_dict()
    bat_rate = ((hist[TARGET] * w_).groupby(hist["batter"]).sum() / w_.groupby(hist["batter"]).sum()).to_dict()
    test_pitch = pitch[pitch["game_date"] >= c2]
    st = T_LINE.starters_table(test_pitch)
    slot_lookup = {(g, t, b): s for g, t, b, s in zip(st["game_pk"], st["batting_team"], st["batter"], st["slot"])}
    ev = M.build_events(test_pitch)
    # 타석 결과·투구손·타석 방향을 마지막 투구 행에서 붙인다
    tp = test_pitch.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    last = tp.groupby(["game_pk", "at_bat_number"], sort=False).tail(1)
    last = last[last["events"].notna()]
    add = pd.DataFrame({"game_pk": last["game_pk"].values, "at_bat_number": last["at_bat_number"].values,
                        "event": last["events"].values,
                        "p_throws": last["p_throws"].values if "p_throws" in last.columns else None,
                        "stand": last["stand"].values if "stand" in last.columns else None})
    ev = ev.merge(add, on=["game_pk", "at_bat_number"], how="left")
    d = M.decision_rows(ev, tables, slot_lookup, base_x, bat_rate, tables["lg"])
    ex = extras(ev)
    assert len(ex) == len(d), f"행 수 불일치 {len(ex)} vs {len(d)}"
    d = pd.concat([d.reset_index(drop=True), ex], axis=1)
    rp = d[d["role"] == "불펜"].copy()
    report(rp)
    report_mid(rp)
    report_rules(rp)


if __name__ == "__main__":
    main()
