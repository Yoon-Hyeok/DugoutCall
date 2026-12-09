"""
라인업 추천 vs 실제 라인업 비교
------------------------------------------------------------
질문: 앱의 타순 추천(최다 출전 타순 우선 + xwOBA·타구속도 점수 + 상대 선발 투구손 반영)은
      실제 경기 타순과 얼마나 가까운가? 투구손 반영은 실제로 더 가깝게 만드는가?

방법
  · 각 (경기, 타격팀)의 실제 선발 9명과 그 타순(처음 등장한 순서 1~9) = 정답. 입력 = 그 9명(순서를 섞은 것).
  · 선수 정보(최다 출전 타순, xwOBA, 타구속도, 투구손별 스플릿)는 과거 구간(P1+P2)으로만 만들고, 평가는 P3 경기.
  · 앱 알고리즘(battingOrderSuggestion)을 그대로 옮긴 함수로 배치하고, 방식별로 비교:
      A) xwOBA 높은 순                      (단순 기준)
      B) 전체 최다 출전 타순 + 점수           (투구손 반영 없음)
      C) 현재 앱: 투구손별 타순(15%p 규칙) + 투구손 스플릿 점수
      D) 투구손별 타순만(규칙 없이 항상) + 투구손 스플릿 점수
      E) 직전 경기 라인업 그대로              (참고용 기준선: 같은 팀의 직전 경기 타순)
  · 지표: 정확히 같은 자리 비율, 평균 절대 슬롯 오차, 스피어만 순위상관 (모두 선수 단위로 집계)
  · 주의: 실제 라인업은 감독의 선택이지 최적이 아닙니다. 이 비교는 "관행과 얼마나 가까운가"입니다.

    python 29_backtest_lineup.py
입력: statcast_raw_*.parquet     산출물: backtest_lineup.csv (참고용)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, TARGET

LINEUP_SPLIT_K = 150
K_GRID = (0, 50, 100, 150, 300, 600, 1500)    # 0 = 순수 스플릿(수축 없음). 1500 은 사실상 스플릿 미반영에 가까움
GAIN_MIN = 0.15
MIN_STARTS = 20
MIN_HAND_STARTS = 15
EV_MEAN, EV_SD = 88.8, 2.7


def starters_table(pitch):
    """(game, 타격팀, 타자) 별 처음 등장 순서 → 타순 1~9. 상대 선발 투구손 포함"""
    p = pitch.sort_values(["game_pk", "at_bat_number", "pitch_number"])
    first = p.groupby(["game_pk", "batting_team", "batter"], as_index=False).agg(
        ab=("at_bat_number", "min"), w=("season_weight", "first"), date=("game_date", "first"))
    hand = p.groupby(["game_pk", "batting_team"])["p_throws"].first().rename("opp_hand").reset_index()
    first = first.sort_values(["game_pk", "batting_team", "ab"])
    first["slot"] = first.groupby(["game_pk", "batting_team"]).cumcount() + 1
    st = first[first["slot"] <= 9].merge(hand, on=["game_pk", "batting_team"], how="left")
    return st


def slot_info(st):
    """선수별 전체/투구손별 가중 최빈 타순과 15%p 규칙 통과 여부"""
    def mode_table(x):
        t = x.pivot_table(index="batter", columns="slot", values="w", aggfunc="sum", fill_value=0.0)
        c = x.pivot_table(index="batter", columns="slot", values="w", aggfunc="count", fill_value=0)
        return t, c
    tw, tc = mode_table(st)
    info = pd.DataFrame(index=tw.index)
    info["slot"] = tw.idxmax(axis=1)
    info["starts"] = tc.sum(axis=1)
    for h in ("L", "R"):
        sh = st[st["opp_hand"] == h]
        if sh.empty:
            continue
        hw, hc = mode_table(sh)
        hw, hc = hw.reindex(info.index, fill_value=0.0), hc.reindex(info.index, fill_value=0)
        n = hc.sum(axis=1)
        hs = hw.idxmax(axis=1)
        cnt_h = pd.Series([hc.at[b, s] if n[b] > 0 else 0 for b, s in zip(hc.index, hs)], index=hc.index)
        cnt_o = pd.Series([hc.at[b, s] if s in hc.columns else 0 for b, s in zip(hc.index, info["slot"])], index=hc.index)
        info[f"n_{h}"] = n
        info[f"slot_{h}_raw"] = np.where(n > 0, hs, np.nan)
        info[f"slot_{h}"] = np.where((n >= MIN_HAND_STARTS) & (hs != info["slot"]) & ((cnt_h - cnt_o) / n.replace(0, np.nan) >= GAIN_MIN), hs, np.nan)
    return info[info["starts"] >= MIN_STARTS]


def player_stats(pa_src):
    s = pa_src.copy()
    w = s["season_weight"]
    ov = (s[TARGET] * w).groupby(s["batter"]).sum() / w.groupby(s["batter"]).sum()
    ev = (s["launch_speed"].fillna(EV_MEAN) * w).groupby(s["batter"]).sum() / w.groupby(s["batter"]).sum()
    sp = s.groupby(["batter", "p_throws"]).agg(x=(TARGET, "mean"), n=(TARGET, "size"))
    return ov, ev, sp


def rate(b, hand, ov, sp, k):
    o = ov.get(b, np.nan)
    if hand is None or k is None or (b, hand) not in sp.index or np.isnan(o):
        return o
    x, n = sp.at[(b, hand), "x"], sp.at[(b, hand), "n"]
    w = n / (n + k)
    return x * w + o * (1 - w)


def recommend(players, scores, slots):
    """App.jsx battingOrderSuggestion 의 단계별 배정을 그대로 옮김. scores: 점수, slots: 선호 타순(없으면 None)"""
    assigned = {}
    remaining = list(players)
    for sl in range(1, 10):
        cands = [p for p in remaining if slots.get(p) == sl]
        if not cands:
            continue
        ch = max(cands, key=lambda p: scores[p])
        assigned[sl] = ch
        remaining.remove(ch)
    remaining.sort(key=lambda p: (slots.get(p) is None, -scores[p]))
    for p in remaining:
        empties = [i for i in range(1, 10) if i not in assigned]
        if not empties:
            break
        t = min(empties, key=lambda e: abs(e - slots[p])) if slots.get(p) is not None else empties[0]
        assigned[t] = p
    return {p: sl for sl, p in assigned.items()}


def spearman(a, b):
    ra, rb = pd.Series(a).rank().values, pd.Series(b).rank().values
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else np.nan


def run():
    pitch, pa = load_pa()
    _, c2 = period_cuts(pa)
    pit_hist = pitch[pitch["game_date"] < c2]
    pit_test = pitch[pitch["game_date"] >= c2]
    src = pa[pa["game_date"] < c2]
    ov, ev, sp = player_stats(src)
    info = slot_info(starters_table(pit_hist))
    test = starters_table(pit_test)
    test = test.sort_values(["batting_team", "date", "game_pk"])
    print(f"과거 구간 ~{pd.Timestamp(c2).date()} 로 선수 정보 생성 ({len(info):,}명) / 평가 라인업 {test.groupby(['game_pk','batting_team']).ngroups:,}개")

    # 직전 경기 라인업 (E)
    rows = {k: [] for k in "ABCDE"}
    for _, tg in test.groupby("batting_team"):
        last = None
        for _, g in tg.groupby("game_pk", sort=False):
            if len(g) < 9:
                continue
            players = g["batter"].tolist(); actual = dict(zip(g["batter"], g["slot"])); hand = g["opp_hand"].iloc[0]
            def sc(h, k):
                return {p: (rate(p, h, ov, sp, k) if not np.isnan(ov.get(p, np.nan)) else 0.31)
                        + (ev.get(p, EV_MEAN) - EV_MEAN) / EV_SD * 0.004 for p in players}
            base_slot = {p: (int(info.at[p, "slot"]) if p in info.index else None) for p in players}
            hand_slot = {}
            hand_raw = {}
            for p in players:
                v = base_slot[p]
                if p in info.index and f"slot_{hand}" in info.columns and not np.isnan(info.at[p, f"slot_{hand}"]):
                    v = int(info.at[p, f"slot_{hand}"])
                hand_slot[p] = v
                r = info.at[p, f"slot_{hand}_raw"] if p in info.index and f"slot_{hand}_raw" in info.columns else np.nan
                hand_raw[p] = int(r) if (p in info.index and not np.isnan(r) and info.at[p, f"n_{hand}"] >= MIN_HAND_STARTS) else base_slot[p]
            s_none, s_hand = sc(None, None), sc(hand, LINEUP_SPLIT_K)
            recs = {
                "A": {p: i + 1 for i, p in enumerate(sorted(players, key=lambda p: -s_none[p]))},
                "B": recommend(players, s_none, base_slot),
                "C": recommend(players, s_hand, hand_slot),
                "D": recommend(players, s_hand, hand_raw),
            }
            for kk in K_GRID:
                recs[f"K{kk}"] = recommend(players, sc(hand, kk), hand_slot)
            if last is not None:
                lp = {p: int(s) for p, s in last.items() if p in players}
                recs["E"] = recommend(players, s_none, {p: lp.get(p) for p in players})
            for k, rec in recs.items():
                rows.setdefault(k, [])
                a = np.array([actual[p] for p in players]); r = np.array([rec[p] for p in players])
                rows[k].append((float((a == r).mean()), float(np.abs(a - r).mean()), spearman(a, r)))
            last = actual
    out = []
    names = {"A": "A xwOBA 순", "B": "B 전체 최다 출전 타순", "C": "C 현재 앱(투구손 타순+스플릿, 15%p 규칙)", "D": "D 투구손 타순(규칙 없음)", "E": "E 직전 경기 라인업(참고)"}
    for k in "ABCDE":
        if not rows[k]:
            continue
        r = np.array(rows[k])
        out.append(dict(방식=names[k], 같은자리비율=r[:, 0].mean(), 평균절대슬롯오차=r[:, 1].mean(), 순위상관=np.nanmean(r[:, 2]), 라인업수=len(r),
                        se_같은자리=r[:, 0].std() / np.sqrt(len(r))))
    for kk in K_GRID:
        r = np.array(rows[f"K{kk}"])
        out.append(dict(방식=f"C 와 같은 방식, 스플릿 K={kk}" + (" ← 앱" if kk == LINEUP_SPLIT_K else ""), 같은자리비율=r[:, 0].mean(), 평균절대슬롯오차=r[:, 1].mean(), 순위상관=np.nanmean(r[:, 2]),
                        라인업수=len(r), se_같은자리=r[:, 0].std() / np.sqrt(len(r))))
    tab = pd.DataFrame(out)
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    tab.to_csv("backtest_lineup.csv", index=False)
    print("저장됨: backtest_lineup.csv")

    # ---- 스플릿 수축 K 자체의 예측 정확도: P3 의 각 타석에서 '타자 전체 xwOBA + 상대 투구손 스플릿을 pa/(pa+K) 만큼' 예측이 실제 xwOBA 를 얼마나 맞히는가 ----
    t = pa[pa["game_date"] >= c2][["batter", "p_throws", TARGET]].dropna().copy()
    t = t[t["batter"].isin(ov.index)]
    spr = sp.reset_index().rename(columns={"x": "sx", "n": "sn"})
    t = t.merge(spr, on=["batter", "p_throws"], how="left")
    o_ = t["batter"].map(ov).values
    sx = t["sx"].values; sn = np.nan_to_num(t["sn"].values, nan=0.0); y = t[TARGET].values
    has = ~np.isnan(sx)
    print(f"\n[스플릿 수축 K 예측 정확도] P3 타석 {len(t):,}개 (과거 스플릿 기록 있는 타석 {has.mean():.1%}) — 예측 = 전체 xwOBA + (스플릿−전체)·n/(n+K)")
    print("    K        MSE        전체xwOBA만 대비 개선(1e-5)")
    base_mse = np.mean((y - o_) ** 2)
    for kk in (0, 25, 50, 100, 150, 250, 400, 700, 1500):
        w_ = np.where(has, sn / (sn + kk) if kk > 0 else 1.0, 0.0)
        pred = o_ + (np.where(has, sx, o_) - o_) * w_
        m = np.mean((y - pred) ** 2)
        print(f"    {kk:<6} {m:.6f}   {(base_mse - m) * 1e5:+8.2f}" + ("   ← 앱" if kk == LINEUP_SPLIT_K else ""))


if __name__ == "__main__":
    run()
