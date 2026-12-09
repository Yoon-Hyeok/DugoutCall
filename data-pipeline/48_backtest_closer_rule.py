"""
마무리 분류 규칙 비교 (세이브 상황 기반 후보 vs 현재 규칙)
------------------------------------------------------------
배경: 46번에서 마무리 분류의 재현율이 어느 반감기에서도 0.33~0.38로 낮았다. 09번의 현재 규칙은 '가중 등판 8회 이상 & 팀 경기의 마지막 투수 비율 ≥ 0.4'인데,
      '마지막에 던졌다'는 점수차와 무관(대패 정리, 연장 등)해서 실제 마무리 역할(세이브 상황)을 잘 못 잡을 수 있다.

정답: 기준일 이후 21일 동안 '세이브 상황 마무리 등판'이 2회 이상인 투수 = 마무리.
      세이브 상황 마무리 등판 = 9회 이후 등판 시작, 등판 시작 때 팀이 1~3점 앞섬, 그 경기의 마지막 투수.  (공식 세이브 기록과는 다르다: 이닝 수·주자 조건은 보지 않음.)
      정답 평가 대상은 21일 동안 등판 2회 이상이고 과거 선발 비율이 0.5 미만인 투수.
후보 규칙 (기준일 이전 경기만, 반감기 120일 — 09번과 같은 감쇠):
  현재        가중 등판 ≥ 8 & 마지막 투수 비율 ≥ 0.4
  세이브상황a  세이브 상황 등판(9회+ 등판 시작, 1~3점 앞섬) 가중 횟수 ≥ 3
  세이브상황b  세이브 상황 등판 가중 횟수 ≥ 5
  비율        세이브 상황 등판 비율 ≥ 0.25 & 가중 등판 ≥ 8
  비율-낮음    세이브 상황 등판 비율 ≥ 0.15 & 가중 등판 ≥ 8
  현재 OR a    현재 규칙이거나 세이브상황a
  현재 AND a   현재 규칙이고 세이브상황a
평가: 정밀도·재현율·F1, 현재 규칙 대비 정확도 차이와 짝지은 z, 시즌별 F1, 시즌 초(개막 후 30일 이내) F1.
주의: 정답과 후보 규칙이 비슷한 정의(세이브 상황)라 후보가 유리하다. '현재' 규칙의 정의(마지막 투수)로도 정답을 만들어 두 정답에서 모두 확인한다(정답 B: 21일간 마지막 투수 비율 ≥ 0.4 & 등판 3회 이상, 46번과 같음).

    python 48_backtest_closer_rule.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa

HALF = 120
WINDOW_DAYS, STEP_DAYS, OPEN_PLUS = 21, 14, 7


def game_table(pitch):
    d = pitch.sort_values(["game_pk", "fielding_team", "at_bat_number", "pitch_number"])
    g = d.groupby(["game_pk", "fielding_team"])
    d = d.assign(_first=g.cumcount() == 0, _last=g.cumcount(ascending=False) == 0)
    diff = (pd.to_numeric(d["fld_score"], errors="coerce") - pd.to_numeric(d["bat_score"], errors="coerce"))
    d = d.assign(_diff=diff)
    ent = d.groupby(["game_pk", "pitcher"], sort=False).head(1).set_index(["game_pk", "pitcher"])
    t = d.groupby(["game_pk", "pitcher"]).agg(date=("game_date", "first"), is_start=("_first", "max"), is_finish=("_last", "max")).reset_index()
    t = t.set_index(["game_pk", "pitcher"])
    t["entry_inn"] = ent["inning"].reindex(t.index).astype(float).values
    t["entry_diff"] = ent["_diff"].reindex(t.index).values
    t = t.reset_index()
    t["save_entry"] = ((t["entry_inn"] >= 9) & (t["entry_diff"] >= 1) & (t["entry_diff"] <= 3)).astype(int)
    t["save_app"] = (t["save_entry"].astype(bool) & t["is_finish"] & ~t["is_start"]).astype(int)
    return t


def past_features(G, now):
    age = (now - G["date"]).dt.days.values
    G = G.assign(w=0.5 ** (age / HALF))
    app = G.groupby("pitcher")["w"].sum().rename("app_w")
    st = G[G["is_start"]].groupby("pitcher")["w"].sum().rename("st_w")
    fin = G[G["is_finish"]].groupby("pitcher")["w"].sum().rename("fin_w")
    se = G[G["save_entry"] == 1].groupby("pitcher")["w"].sum().rename("se_w")
    R = pd.concat([app, st, fin, se], axis=1).fillna(0)
    R["start_rate"] = R["st_w"] / R["app_w"]
    R["fin_rate"] = R["fin_w"] / R["app_w"]
    R["se_rate"] = R["se_w"] / R["app_w"]
    return R[(R["app_w"] >= 1.5) & (R["start_rate"] < 0.5)]


RULES = {
    "현재": lambda R: (R["app_w"] >= 8) & (R["fin_rate"] >= 0.4),
    "세이브상황a (≥3)": lambda R: R["se_w"] >= 3,
    "세이브상황b (≥5)": lambda R: R["se_w"] >= 5,
    "비율 ≥0.25": lambda R: (R["app_w"] >= 8) & (R["se_rate"] >= 0.25),
    "비율 ≥0.15": lambda R: (R["app_w"] >= 8) & (R["se_rate"] >= 0.15),
    "현재 OR a": lambda R: ((R["app_w"] >= 8) & (R["fin_rate"] >= 0.4)) | (R["se_w"] >= 3),
    "현재 AND a": lambda R: ((R["app_w"] >= 8) & (R["fin_rate"] >= 0.4)) & (R["se_w"] >= 3),
}


def collect(G):
    seasons = sorted(G["date"].dt.year.unique())
    rows = []
    for yr in seasons[1:]:
        yd = G["date"][G["date"].dt.year == yr]
        open_day = yd.min()
        t = open_day + pd.Timedelta(days=OPEN_PLUS)
        end = yd.max() - pd.Timedelta(days=WINDOW_DAYS)
        while t <= end:
            W = G[(G["date"] >= t) & (G["date"] < t + pd.Timedelta(days=WINDOW_DAYS))]
            g = W.groupby("pitcher").agg(app=("is_finish", "size"), fin=("is_finish", "sum"), sv=("save_app", "sum"))
            g = g[g["app"] >= 2]
            R = past_features(G[G["date"] < t], t)
            common = g.index.intersection(R.index)
            if len(common):
                g, Rc = g.loc[common], R.loc[common]
                base = dict(t=t, season=yr, early=(t - open_day).days <= 30, pitcher=common,
                            truth_a=(g["sv"] >= 2).values, truth_b=((g["app"] >= 3) & (g["fin"] / g["app"] >= 0.4)).values)
                for name, fn in RULES.items():
                    rows.append(pd.DataFrame({**base, "rule": name, "pred": fn(Rc).values}))
            t += pd.Timedelta(days=STEP_DAYS)
    return pd.concat(rows, ignore_index=True)


def prf(p, y):
    tp = int((p & y).sum()); prec = tp / p.sum() if p.sum() else np.nan; rec = tp / y.sum() if y.sum() else np.nan
    f1 = 2 * prec * rec / (prec + rec) if tp > 0 else 0.0
    return prec, rec, f1


def report(R, truth, label):
    base = R[R["rule"] == "현재"].reset_index(drop=True)
    y = base[truth].values
    print(f"\n[{label}] (기준일, 투수) 쌍 {len(base):,}개, 정답 마무리 {int(y.sum()):,}개 ({y.mean():.1%})")
    print(f"  {'규칙':<16}{'예측 수':>8}{'정밀도':>8}{'재현율':>8}{'F1':>7}{'정확도':>8}{'d':>8}{'z':>7}")
    ok0 = (base["pred"].values == y).astype(float)
    for name in RULES:
        S = R[R["rule"] == name].reset_index(drop=True)
        p = S["pred"].values
        pr, rc, f1 = prf(p, y)
        ok = (p == y).astype(float)
        d = ok - ok0
        z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if name != "현재" and d.std() > 0 else float("nan")
        print(f"  {name:<16}{int(p.sum()):>8,}{pr:>8.3f}{rc:>8.3f}{f1:>7.3f}{ok.mean():>8.4f}{(ok.mean() - ok0.mean()):>8.4f}{z:>7.2f}")
    seasons = sorted(R["season"].unique())
    print("  시즌별 F1: " + " ".join(f"{y_}" for y_ in seasons) + " | 시즌 초 F1(전체 시즌 합)")
    for name in RULES:
        S = R[R["rule"] == name]
        cells = [f"{prf(S[S['season'] == s]['pred'].values, S[S['season'] == s][truth].values)[2]:.3f}" for s in seasons]
        E = S[S["early"]]
        print(f"    {name:<16}" + "  ".join(cells) + f"  | {prf(E['pred'].values, E[truth].values)[2]:.3f}")


def run():
    pitch, _ = load_pa()
    G = game_table(pitch)
    print(f"(경기, 투수) 행 {len(G):,}개, 세이브 상황 등판 {int(G['save_entry'].sum()):,}회, 근사 세이브 {int(G['save_app'].sum()):,}회")
    R = collect(G)
    report(R, "truth_a", "정답 A: 21일간 세이브 상황 마무리 등판 ≥ 2")
    report(R, "truth_b", "정답 B: 21일간 마지막 투수 비율 ≥ 0.4 & 등판 ≥ 3 (현재 규칙과 같은 정의)")


if __name__ == "__main__":
    run()
