"""
"표본 적음" 표시 기준(스플릿 15타석) 검증 — 스플릿 타석 수 구간별로 '원본 스플릿 값'이 믿을 만한가
------------------------------------------------------------
앱은 손 상대 스플릿을 pa/(pa+150) 비중으로 선수 전체 xwOBA 쪽에 수축해 쓰고(shrinkSplit), 화면에는 수축 전 '실제 기록'을
보여주며 스플릿이 15타석 미만이면 "표본 적음"을 붙인다. 15라는 값은 수축 강도(K=150)와 연결돼 있지 않다.

방법 (45번과 같은 시간 분할·시즌 가중치)
  · 타자 = (타자, 상대 투수 손) 스플릿, 투수 = (투수, 상대 타자 타석 방향) 스플릿을 따로 평가한다.
  · 예측 대상: 평가 구간 각 타석의 실제 wOBA.  예측 세 가지:
      A 원본 스플릿 평균  ·  B 선수 전체 평균(스플릿 무시)  ·  C 앱 수축값(K=150)
  · 과거 스플릿 타석 수(n) 구간별로 RMSE 와 B 대비 제곱오차 차이(d = MSE_x − MSE_B, 음수면 B보다 정확, z = 짝지은 t 값)를 본다.
  · 'A 가 B 보다 나아지는 첫 구간'이 원본 값을 그대로 믿어도 되는 표본 크기, 'A 가 B 보다 나쁜 구간'은 "표본 적음"으로 표시해야 할 구간이다.

실행:  python 55_validate_low_sample_flag.py      (statcast_raw_*.parquet 필요, 인터넷 불필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

K = 150                                   # 앱 SPLIT_SHRINK_K
BINS = [(1, 4), (5, 9), (10, 14), (15, 29), (30, 59), (60, 119), (120, 10 ** 9)]
CUR_FLAG = 15                             # 현재 "표본 적음" 기준


def agg(src, keys):
    t = src.assign(_x=src[TARGET] * src["season_weight"])
    g = t.groupby(keys).agg(x=("_x", "sum"), w=("season_weight", "sum"), n=("_x", "size"))
    g["m"] = g["x"] / g["w"]
    return g


def paired(se, se0):
    d = se - se0
    sd = d.std(ddof=1) if len(d) > 2 else 0
    return float(d.mean()), (float("nan") if not sd else float(d.mean() / (sd / np.sqrt(len(d)))))


def label(lo, hi):
    return f"{lo}~{hi}" if hi < 10 ** 8 else f"{lo}+"


def run_side(name, src, ev, ent, ev_hand_col, src_hand_col):
    """ent = 'batter' | 'pitcher'.  스플릿 키 = (ent, 상대 손)"""
    overall = agg(src, ent)
    sp = agg(src, [ent, src_hand_col])
    y = ev["woba"].values
    o = ev[ent].map(overall["m"]).values
    keys = pd.Series(list(zip(ev[ent], ev[ev_hand_col])))
    m = keys.map(sp["m"]).values
    n = keys.map(sp["n"]).values
    ok = ~np.isnan(o) & ~np.isnan(m) & ~np.isnan(n)
    y, o, m, n = y[ok], o[ok], m[ok], n[ok]
    w = n / (n + K)
    c = o * (1 - w) + m * w
    seA, seB, seC = (m - y) ** 2, (o - y) ** 2, (c - y) ** 2
    print(f"\n  [{name}] 평가 타석 {len(y):,} (과거 스플릿 기록이 있는 경우만)")
    print(f"  {'스플릿 타석':<10}{'평가 타석':>10}{'RMSE A원본':>12}{'B전체':>9}{'C수축':>9}{'A−B d_mse':>12}{'z':>7}{'C−B d_mse':>12}{'z':>7}   해석")
    first_ok = None
    for lo, hi in BINS:
        s = (n >= lo) & (n <= hi)
        if s.sum() < 500:
            continue
        dA, zA = paired(seA[s], seB[s]); dC, zC = paired(seC[s], seB[s])
        if dA > 0 and zA > 2:
            verdict = "원본이 전체보다 나쁨 → 표본 적음 표시 필요"
        elif dA <= 0 or (zA == zA and zA < 2):
            verdict = "원본이 전체보다 나쁘다고 말할 근거 없음"
            if first_ok is None and dA <= 0:
                first_ok = (lo, hi)
        else:
            verdict = ""
        print(f"  {label(lo, hi):<10}{int(s.sum()):>10,}{np.sqrt(seA[s].mean()):>12.5f}{np.sqrt(seB[s].mean()):>9.5f}{np.sqrt(seC[s].mean()):>9.5f}"
              f"{dA:>12.6f}{zA:>7.2f}{dC:>12.6f}{zC:>7.2f}   {verdict}")
    below = (n < CUR_FLAG)
    dA, zA = paired(seA[below], seB[below]) if below.sum() > 10 else (np.nan, np.nan)
    print(f"  현재 기준(15타석 미만) 전체: 평가 타석 {int(below.sum()):,}, A−B d_mse {dA:+.6f} (z {zA:.2f})")
    print(f"  → 원본이 전체 평균보다 처음으로 나쁘지 않아지는 구간: {label(*first_ok) if first_ok else '없음'}  (현재 표시 기준 {CUR_FLAG})")


def run_experiment(label_, src, ev):
    print(f"\n[{label_}] 원본 타석 {len(src):,} · 평가 {len(ev):,}")
    run_side("타자 — 상대 투수 손 스플릿", src, ev, "batter", "p_throws", "p_throws")
    run_side("투수 — 상대 타자 타석 방향 스플릿", src, ev, "pitcher", "stand", "stand")


def run():
    pitch, pa = load_pa()
    c1, c2 = period_cuts(pa)
    P1, P2, P3 = split_periods(pa, c1, c2)
    print(f"구간: P1 ~{pd.Timestamp(c1).date()} / P2 ~{pd.Timestamp(c2).date()} / P3 이후 | 타석 P1 {len(P1):,} · P2 {len(P2):,} · P3 {len(P3):,}")
    run_experiment("실험 A: 원본 P1+P2, 평가 P3", pd.concat([P1, P2]), P3)
    run_experiment("실험 B: 원본 P1, 평가 P2", P1, P2)
    print("\n해석 방법: A−B 가 양수(원본이 전체보다 오차가 큼)이고 z>2 인 구간까지가 '표본 적음'이어야 한다."
          "\n그 경계가 15보다 훨씬 크면 표시 기준을 올리거나, '표본 적음' 대신 반영 비율(n/(n+150))을 보여주는 방식을 검토한다.")


if __name__ == "__main__":
    run()
