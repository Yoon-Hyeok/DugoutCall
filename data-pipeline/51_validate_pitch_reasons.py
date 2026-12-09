"""
투구 추천 근거 칩의 ±5% 구간("평균과 비슷") 검증
------------------------------------------------------------
앱은 구종별 근거 칩에서 타자 피해(bDmg)·투수 피해(pDmg)·헛스윙(pWhiff×bWhiff)이 리그 평균 대비 ±5%(헛스윙도 ±5%) 안이면
"평균과 비슷"으로 표시하고, 넘으면 "타자가 강한 구종/약한 구종" 등을 붙인다. 5%라는 값은 근거 없이 정한 표시 기준이다.

질문: 수축된 개인 비율(앱이 쓰는 값)이 5% 안/밖일 때 실제로 어떤 일이 일어나는가?
방법: 39번과 같은 시간 분할(과거 75%로 표, 마지막 25% 투구로 확인). 검증 투구마다 타자·투수 수축 비율을 구하고 구간(≤0.85, ~0.90, ~0.95, 0.95~1.05, ~1.10, ~1.15, 1.15 초과)으로 나눈 뒤
      실제 비율 = Σ(실제 값) ÷ Σ(리그 기준값) 을 예측 비율(구간 안 평균)과 비교한다. 타자 단위 부트스트랩(200회)으로 오차를 구한다.
      · 타자 피해: 실제 xw_bip(인플레이 기대 wOBA, 아니면 0) / 리그(카운트×구종) 평균.  · 투수 피해: 같은 방식 투수 기준.  · 헛스윙: 타자×투수 곱 비율의 구간별 실제 헛스윙률 / 리그.
해석: 구간 안에서 실제 비율이 예측 비율 쪽으로 움직이면 그 구간의 표시는 근거가 있고, 5% 안쪽 구간의 실제 비율이 1과 구분되지 않으면 "평균과 비슷"이 맞다.
      5%는 정확도 문제가 아니라 '표시할 만한 크기'의 기준이라, 결과가 연속적이면(구간이 커질수록 실제도 같이 커짐) 값 자체를 바꿀 근거는 없다.

    python 51_validate_pitch_reasons.py      (statcast_raw_*.parquet 필요, 인터넷 불필요)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts
from pitch_utils import add_pitch_flags

SHRINK_METRIC = {"dmg": 250, "whiff": 120, "gb": 150, "air": 150, "k": 600, "bip": 150, "swing": 120}
MET = ["swing", "whiff", "bip", "gb", "air", "k", "dmg"]
FLAG = {"swing": "swing", "whiff": "whiff", "bip": "bip", "gb": "gb", "air": "air", "k": "k_end", "dmg": "xw_bip"}
EDGES = [0, 0.85, 0.90, 0.95, 1.05, 1.10, 1.15, 10]
LABELS = ["≤0.85", "0.85~0.90", "0.90~0.95", "0.95~1.05 (표시 안 함)", "1.05~1.10", "1.10~1.15", ">1.15"]
rng = np.random.default_rng(7)

print("데이터 로드…")
df, pa = load_pa()
c1, c2 = period_cuts(pa)
d = add_pitch_flags(df)
d = d[d["stand"].isin(["L", "R"])].copy()
d["game_date"] = pd.to_datetime(d["game_date"])
past = d[d["game_date"] < c2].copy()
test = d[d["game_date"] >= c2].copy()
for c in ("batter", "pitcher"):
    past[c] = past[c].astype("int64"); test[c] = test[c].astype("int64")
print(f"과거 투구 {len(past):,} · 검증(P3) 투구 {len(test):,}  (경계 {pd.Timestamp(c2).date()})")


def wsum(x, by, cols):
    t = x[by + ["w"]].copy()
    for c in cols:
        t[c] = x[c] * x["w"]
    return t.groupby(by)[["w"] + cols].sum().reset_index()


def rates(x, by):
    s = wsum(x, by, [FLAG[m] for m in MET])
    o = s[by + ["w"]].rename(columns={"w": "n"}).copy()
    for m in MET:
        o[m] = s[FLAG[m]] / s["w"]
    return o


lgAll = rates(past, ["pitch_type"]).set_index("pitch_type")
lgBk = rates(past, ["bucket", "pitch_type"]).set_index(["bucket", "pitch_type"])
bat = rates(past, ["batter", "pitch_type"]).set_index(["batter", "pitch_type"])
pit = rates(past, ["pitcher", "pitch_type"]).set_index(["pitcher", "pitch_type"])


def attach(t, ent, key, tag, k_map):
    j = t[key].merge(ent.reset_index(), on=key, how="left", suffixes=("", "_e"))
    n = j["n"].fillna(0).to_numpy()
    for m in MET:
        la = t["pitch_type"].map(lgAll[m]).to_numpy()
        e = j[m].to_numpy()
        e = np.where(np.isnan(e), 0, e)
        r = (n * e + k_map[m] * la) / (n + k_map[m])
        t[f"{tag}_{m}"] = np.where(la > 0, r / np.where(la > 0, la, 1), 1.0)
    t[f"{tag}_n"] = n
    return t


T0 = test[test["pitch_type"].isin(lgAll.index)].copy()
idx = pd.MultiIndex.from_frame(T0[["bucket", "pitch_type"]])
for m in ("dmg", "whiff"):
    base = lgBk[m].reindex(idx).to_numpy()
    T0[f"lg_{m}"] = np.where(np.isnan(base), T0["pitch_type"].map(lgAll[m]).to_numpy(), base)
T0 = attach(T0, bat, ["batter", "pitch_type"], "rb", SHRINK_METRIC)
T0 = attach(T0, pit, ["pitcher", "pitch_type"], "rp", SHRINK_METRIC)
T0["rw"] = T0["rb_whiff"] * T0["rp_whiff"]
print(f"검증 투구(레퍼토리 구종) {len(T0):,}")


def table(label, ratio_col, y_col, lg_col, group_col):
    x = T0[ratio_col].to_numpy(); y = T0[y_col].to_numpy(); lg = T0[lg_col].to_numpy(); w = T0["w"].to_numpy()
    b = pd.cut(x, EDGES, labels=LABELS, include_lowest=True)
    g = pd.DataFrame({"g": T0[group_col].to_numpy(), "b": b, "wy": w * y, "wl": w * lg, "wx": w * lg * x, "n": 1})
    S = g.groupby(["g", "b"], observed=False)[["wy", "wl", "wx", "n"]].sum()
    gids = S.index.get_level_values(0).unique().to_numpy()
    arr = {b_: S.xs(b_, level=1).reindex(gids).fillna(0).to_numpy() for b_ in LABELS}
    print(f"\n[{label}]  (실제 비율 = Σ실제 ÷ Σ리그 기준값,  예측 비율 = 구간 안 기준값 가중 평균)")
    print(f"  {'구간':<24}{'투구 수':>10}{'비중':>7}{'예측 비율':>10}{'실제 비율':>10}{'± 오차':>8}")
    tot = sum(a[:, 3].sum() for a in arr.values())
    for b_ in LABELS:
        a = arr[b_]
        if a[:, 3].sum() < 300:
            continue
        pred = a[:, 2].sum() / a[:, 1].sum(); real = a[:, 0].sum() / a[:, 1].sum()
        bs = []
        for _ in range(200):
            ii = rng.integers(0, len(gids), len(gids))
            bs.append(a[ii, 0].sum() / a[ii, 1].sum())
        print(f"  {b_:<24}{int(a[:, 3].sum()):>10,}{a[:, 3].sum() / tot:>7.1%}{pred:>10.3f}{real:>10.3f}{np.std(bs):>8.3f}")


table("타자 피해 (bDmg)", "rb_dmg", "xw_bip", "lg_dmg", "batter")
table("투수 피해 (pDmg)", "rp_dmg", "xw_bip", "lg_dmg", "pitcher")
table("헛스윙 (타자×투수)", "rw", "whiff", "lg_whiff", "batter")
