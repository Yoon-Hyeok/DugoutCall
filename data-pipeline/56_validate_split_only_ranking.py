"""
"스플릿만" 비교 검증 — 상대 선수가 앱 데이터에 없을 때 쓰는 대체 방식(손 상대 스플릿 수축값만으로 순위)이 얼마나 맞는가
------------------------------------------------------------
데이터 없는 투수(또는 타자)를 상대할 때 앱은 투수 모델을 쓸 수 없어, 그 선수의 투타 손만 알고 데이터 있는 선수들의
'그 손 상대 스플릿 수축값'(S)으로 후보를 같은 기준에서 비교한다. 이 순서가 실제 결과 순서와 맞는지 본다.

방법 (45번과 같은 시간 분할·시즌 가중치)
  · 타자는 (타자, 상대 투수 손), 투수는 (투수, 상대 타자 타석 방향) 단위. 평가 구간 평균 wOBA가 40타석 이상인 것만 사용.
  · 같은 손 그룹 안에서 두 선수를 짝지어 '예측이 높은 쪽이 실제로도 높았는가'(순서 정확도)를 센다. 50%가 무작위.
      S 수축 스플릿(앱) · R 원본 스플릿 · O 선수 전체 평균(스플릿 무시)
  · 선수를 20개 묶음으로 나눠 묶음 안에서만 짝을 지어 묶음별 정확도를 구하고, 묶음 간 표준오차로 S−O 차이의 z 를 낸다.
  · 예측 차이가 큰 짝(앱이 확신하는 경우)일수록 정확도가 올라가는지, 과거 스플릿 타석 수 구간별로 어떤지도 본다.

실행:  python 56_validate_split_only_ranking.py      (statcast_raw_*.parquet 필요, 인터넷 불필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

K = 150
MIN_EV_PA = 40
FOLDS = 20
rng = np.random.default_rng(7)


def agg(src, keys):
    t = src.assign(_x=src[TARGET] * src["season_weight"])
    g = t.groupby(keys).agg(x=("_x", "sum"), w=("season_weight", "sum"), n=("_x", "size"))
    g["m"] = g["x"] / g["w"]
    return g


def build(src, ev, ent, hand):
    overall = agg(src, ent)
    sp = agg(src, [ent, hand])
    evg = ev.groupby([ent, hand]).agg(y=("woba", "mean"), ny=("woba", "size")).reset_index()
    evg = evg[evg["ny"] >= MIN_EV_PA]
    evg["O"] = evg[ent].map(overall["m"])
    k = pd.Series(list(zip(evg[ent], evg[hand])))
    evg["R"] = k.map(sp["m"]).values
    evg["n"] = k.map(sp["n"]).values
    evg = evg.dropna(subset=["O", "R", "n"]).copy()
    w = evg["n"] / (evg["n"] + K)
    evg["S"] = evg["O"] * (1 - w) + evg["R"] * w
    return evg


def pair_acc(g, cols=("S", "R", "O"), max_pairs=40000):
    """g: 한 묶음의 행들(같은 손끼리만 짝). 반환: 각 예측의 (맞은 수, 비교 수) 와 짝 정보"""
    out = []
    for _, h in g.groupby("hand_"):
        n = len(h)
        if n < 2:
            continue
        m = min(max_pairs, n * (n - 1) // 2)
        i = rng.integers(0, n, m); j = rng.integers(0, n, m)
        ok = i != j
        i, j = i[ok], j[ok]
        y = h["y"].to_numpy()
        res = {"ydiff": y[i] - y[j], "nmin": np.minimum(h["n"].to_numpy()[i], h["n"].to_numpy()[j])}
        for c in cols:
            res[c] = h[c].to_numpy()[i] - h[c].to_numpy()[j]
        out.append(pd.DataFrame(res))
    return pd.concat(out) if out else pd.DataFrame()


def report(name, evg, hand):
    evg = evg.copy()
    evg["hand_"] = evg[hand]
    evg["fold"] = rng.integers(0, FOLDS, len(evg))
    pieces = []
    for f, g in evg.groupby("fold"):
        p = pair_acc(g)
        if len(p):
            p["fold"] = f; pieces.append(p)
    P = pd.concat(pieces)
    P = P[(P["ydiff"] != 0)]
    ok = {c: (np.sign(P[c]) == np.sign(P["ydiff"])) & (P[c] != 0) for c in ("S", "R", "O")}
    print(f"\n  [{name}] 평가 단위 {len(evg):,}개 · 비교한 짝 {len(P):,}")
    for c, label in (("S", "S 수축 스플릿(앱)"), ("R", "R 원본 스플릿"), ("O", "O 선수 전체 평균")):
        print(f"    {label:<20} 순서 정확도 {ok[c].mean():.4f}")
    pf = pd.DataFrame({"fold": P["fold"], "d_SO": ok["S"].astype(float) - ok["O"].astype(float), "d_RO": ok["R"].astype(float) - ok["O"].astype(float)})
    gf = pf.groupby("fold").mean()
    for col, lab in (("d_SO", "S−O"), ("d_RO", "R−O")):
        v = gf[col]
        print(f"    {lab} 정확도 차이 {v.mean():+.4f} ± {v.std(ddof=1) / np.sqrt(len(v)):.4f} (묶음 {len(v)}개 표준오차, z {v.mean() / (v.std(ddof=1) / np.sqrt(len(v))):.2f})")
    print("    예측 차이(|S 차이|) 구간별 S 정확도 — 앱이 확신할수록 맞는가")
    P["ad"] = P["S"].abs()
    for lo, hi in ((0, 0.005), (0.005, 0.01), (0.01, 0.02), (0.02, 0.04), (0.04, 9)):
        s = (P["ad"] >= lo) & (P["ad"] < hi)
        if s.sum() >= 500:
            print(f"      {lo:.3f}~{hi if hi < 9 else '∞'}: S {ok['S'][s].mean():.4f} · O {ok['O'][s].mean():.4f}  (짝 {int(s.sum()):,})")
    print("    두 선수 중 더 적은 과거 스플릿 타석 수 구간별 (S vs O vs R)")
    for lo, hi in ((1, 14), (15, 59), (60, 119), (120, 10 ** 9)):
        s = (P["nmin"] >= lo) & (P["nmin"] <= hi)
        if s.sum() >= 500:
            print(f"      {lo}~{hi if hi < 10**8 else '∞'}: S {ok['S'][s].mean():.4f} · R {ok['R'][s].mean():.4f} · O {ok['O'][s].mean():.4f}  (짝 {int(s.sum()):,})")


def run_experiment(label, src, ev):
    print(f"\n[{label}] 원본 타석 {len(src):,} · 평가 {len(ev):,}")
    report("타자 — 상대 투수 손 스플릿 (공격 모드: 상대 투수가 데이터 없음)", build(src, ev, "batter", "p_throws"), "p_throws")
    report("투수 — 상대 타자 타석 방향 스플릿 (수비 모드: 상대 타자가 데이터 없음)", build(src, ev, "pitcher", "stand"), "stand")


def run():
    pitch, pa = load_pa()
    c1, c2 = period_cuts(pa)
    P1, P2, P3 = split_periods(pa, c1, c2)
    print(f"구간: P1 ~{pd.Timestamp(c1).date()} / P2 ~{pd.Timestamp(c2).date()} / P3 이후")
    run_experiment("실험 A: 원본 P1+P2, 평가 P3", pd.concat([P1, P2]), P3)
    run_experiment("실험 B: 원본 P1, 평가 P2", P1, P2)
    print("\n해석: S 정확도가 50%보다 의미 있게 높고 R·O 보다 낮지 않으면 '스플릿만' 비교를 추천에 쓸 만하다."
          "\n정확도가 50% 근처이거나 O 보다 낮으면 그 경우에는 추천 대신 참고 표시로만 두는 편이 맞다.")


if __name__ == "__main__":
    run()
