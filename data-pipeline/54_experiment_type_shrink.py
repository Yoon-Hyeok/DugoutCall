"""
구종별 수축 강도 실험 — 53번에서 약하게 나온 구종(커터 FC·너클커브 KC 등)의 수축을 키우면 나아지는가
------------------------------------------------------------
53번 결과: 커터는 수비 순위가 안 맞고(던질 공 ≈ 피할 공), 공격 지수 기울기가 0.57(과대)이었다.
이 스크립트는 53번과 같은 분할·같은 앱 로직으로, 지정한 구종에만 타자·투수 비율 수축 K 를 배수(1·2·4·8·16)로 키워
(a) 공격 지수 기울기(1에 가까울수록 좋음), (b) 그 구종 안에서 수비 '던질 공 vs 피할 공' 차이(음수로 클수록 좋음),
(c) 전체 공격·수비 순위 차이가 나빠지지 않는지를 비교한다.  배수 1 이 현재 앱 설정.

실행:  python 54_experiment_type_shrink.py [구종 ...]     (기본 FC KC.  53번을 한 번 통째로 돌리므로 시간이 걸린다)
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TYPES = sys.argv[1:] or ["FC", "KC"]
MULTS = [1, 2, 4, 8, 16]

print("53번 준비 계산 중… (출력 생략)")
src = (Path(__file__).parent / "53_validate_pitch_by_type.py").read_text(encoding="utf-8")
ns = {"__file__": str(Path(__file__).parent / "53_validate_pitch_by_type.py"), "__name__": "p53"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "53_validate_pitch_by_type.py", "exec"), ns)

MET, SHRINK_METRIC, lgAll, bat, pit = ns["MET"], ns["SHRINK_METRIC"], ns["lgAll"], ns["bat"], ns["pit"]
KEY, ag, boot_gap = ns["KEY"], ns["ag"], ns["boot_gap"]
MULT = {}      # 구종 → 수축 배수 (attach 가 참조)


def attach(t, ent, key, tag, k_map):
    j = t[key].merge(ent.reset_index(), on=key, how="left", suffixes=("", "_e"))
    n = j["n"].fillna(0).to_numpy()
    mult = t["pitch_type"].map(lambda x: MULT.get(x, 1.0)).to_numpy()
    for m in MET:
        la = t["pitch_type"].map(lgAll[m]).to_numpy()
        e = np.where(np.isnan(j[m].to_numpy()), 0, j[m].to_numpy())
        k = k_map[m] * mult
        r = (n * e + k * la) / (n + k)
        t[f"{tag}_{m}"] = np.where(la > 0, r / np.where(la > 0, la, 1), 1.0)
    return t


ns["attach"] = attach     # with_values 가 이 함수를 쓰도록 교체


def slope_of(c, t):
    cc = c[(c["pitch_type"] == t) & c["cand"] & c["ratio"].notna()].copy()
    tot = ag.groupby(KEY)[["dec", "xw"]].sum().rename(columns={"dec": "td", "xw": "tx"}).reset_index()
    cc = cc.merge(tot, on=KEY, how="left")
    cc["bin"] = pd.cut(cc["ratio"], [0, 0.8, 0.9, 1.0, 1.1, 1.25, 10])
    pts = []
    for _, g in cc.groupby("bin", observed=True):
        sd = g["dec"].sum()
        if sd < 100 or g["td"].sum() == 0:
            continue
        ref = g["tx"].sum() / g["td"].sum()
        if ref <= 0:
            continue
        pts.append((g["ratio"].mean() * 100 - 100, (g["xw"].sum() / sd) / ref * 100 - 100, sd))
    if len(pts) < 3:
        return np.nan
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]); w = np.array([p[2] for p in pts], float)
    return float((w * x * y).sum() / (w * x * x).sum()) if (w * x * x).sum() > 0 else np.nan


print(f"\n대상 구종 {TYPES} · 수축 배수 {MULTS} (1 = 현재 앱)")
rows = []
for mult in MULTS:
    MULT.clear(); MULT.update({t: float(mult) for t in TYPES})
    co = ns["pick_offense"](True); cd = ns["pick_defense"](True)
    l0, a0, se_o = boot_gap(co, "batter", "xw", "dec", "look", "avoid")
    t0, a1, se_d = boot_gap(cd, "pitcher", "dmg_sum", "npit", "throw", "avoid")
    row = {"mult": mult, "off_gap": l0 - a0, "off_se": se_o, "def_gap": t0 - a1, "def_se": se_d}
    for t in TYPES:
        row[f"slope_{t}"] = slope_of(co, t)
        s = cd[cd["pitch_type"] == t]
        if s.loc[s.cat == "throw", "npit"].sum() > 500 and s.loc[s.cat == "avoid", "npit"].sum() > 500:
            x, y, se = boot_gap(s, "pitcher", "dmg_sum", "npit", "throw", "avoid")
            row[f"def_{t}"] = x - y; row[f"def_{t}_se"] = se
        else:
            row[f"def_{t}"] = np.nan; row[f"def_{t}_se"] = np.nan
    rows.append(row)

print("\n배수  전체공격차이±σ        전체수비차이±σ")
for r in rows:
    print(f" ×{r['mult']:<3} {r['off_gap']:+.4f} ± {r['off_se']:.4f}   {r['def_gap']:+.5f} ± {r['def_se']:.5f}")
for t in TYPES:
    print(f"\n[{t}]  배수  공격 지수 기울기(1이 정확)   수비 던질−피할 차이±σ (음수일수록 좋음)")
    for r in rows:
        print(f"      ×{r['mult']:<3}  {r[f'slope_{t}']:8.2f}                    {r[f'def_{t}']:+.4f} ± {r[f'def_{t}_se']:.4f}")
print("\n판단 기준: 기울기가 1에 가까워지고 수비 차이가 음수로 커지면서 전체 차이가 나빠지지 않는 가장 작은 배수를 고른다."
      "\n개선이 오차(σ) 안이면 우연일 수 있으므로 앱을 바꾸지 않는다. 바꾼다면 src/pitchAdvice.js 의 구종별 수축 상수와 53번 상수를 같이 고친다.")
