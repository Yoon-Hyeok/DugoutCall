"""
투구 추천 보강 검증 — 2스트라이크 파울 가치 · 주자/아웃 상황 보정 · 카운트 구간별 정확도
------------------------------------------------------------
39·53번이 제외했던 부분을 같은 분할(과거 75%로 표, 마지막 25%로 평가)·같은 앱 로직으로 검증한다. 53번을 한 번 통째로 돌려 준비물을 쓴다.

[A] 2스트라이크·풀카운트 공격: 앱은 파울에 '그 카운트 평균 스윙당 가치'(F)를 줘서 분모에 넣는다(foulCredit).
    파울 가치를 넣은 순위가 넣지 않은 순위보다 실제로 낫나? 평가는 두 가지 — 파울 포함 스윙당 가치, 결과가 난 스윙당 가치.
[B] 주자·아웃 상황 보정(situ): 앱은 병살(1루·2아웃 미만)·희생플라이(3루·2아웃 미만)·삼진(주자 있음·2아웃 미만) 가치를 구종 가치에 더한다.
    상황 보정을 넣은 순위가 넣지 않은 순위보다, '타구 질 + 그 상황의 득점 가치'로 잰 실제 가치에서 낫나? (공격·수비 둘 다)
    · 실제 가치 = 기대 피해(xwOBA) + wOBA 스케일 × (삼진·땅볼·뜬공 결과에 상황 Δ). 앱과 같은 정의라 '예측한 삼진·땅볼·뜬공 비율이 실제로 맞는가'를 시험하는 셈이다.
[C] 카운트 구간별(초구·유리·동률·불리·3볼 등) 노릴 공/참을 공, 던질 공/피할 공 정확도 — 약한 구간이 있는지.

입력: statcast_raw_*.parquet (+ ../data/situation_values.csv, league_constants.csv)    실행: python 57_validate_pitch_situational.py
"""
import contextlib
import io
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
print("53번 준비 계산 중… (출력 생략)")
src = (HERE / "53_validate_pitch_by_type.py").read_text(encoding="utf-8")
ns = {"__file__": str(HERE / "53_validate_pitch_by_type.py"), "__name__": "p53"}
with contextlib.redirect_stdout(io.StringIO()):
    exec(compile(src, "53_validate_pitch_by_type.py", "exec"), ns)

MET, SHRINK_METRIC, attach = ns["MET"], ns["SHRINK_METRIC"], ns["attach"]
lgAll, lgBk, bat, pit = ns["lgAll"], ns["lgBk"], ns["bat"], ns["pit"]
ctx, test, KEY, boot_gap, TWO_STRIKE, BUCKETS = ns["ctx"], ns["test"], ns["KEY"], ns["boot_gap"], ns["TWO_STRIKE"], ns["BUCKETS"]
MIN_USAGE = ns["MIN_USAGE_FOR_PICK"]


def metrics(c, personal=True):
    idxc = pd.MultiIndex.from_frame(c[["bucket", "pitch_type"]])
    tmp = c[["pitch_type", "batter", "pitcher"]].copy()
    if personal:
        tmp = attach(tmp, bat, ["batter", "pitch_type"], "rb", SHRINK_METRIC)
        tmp = attach(tmp, pit, ["pitcher", "pitch_type"], "rp", SHRINK_METRIC)
    mm = {}
    for m in MET:
        base = lgBk[m].reindex(idxc).to_numpy()
        lg = np.where(np.isnan(base), c["pitch_type"].map(lgAll[m]).to_numpy(), base)
        mm[m] = lg * (tmp[f"rb_{m}"].to_numpy() * tmp[f"rp_{m}"].to_numpy() if personal else 1.0)
    return mm


def select_off(c, swv, base, keys):
    """앱의 공격 선택: 가중 평균 대비 edge, 후보(p≥3%) 중 노릴 공 2·참을 공 2"""
    c = c.copy(); c["swv"] = swv; c["base"] = base
    wt = c["p"] * c["base"]
    grp = [c[k] for k in keys]
    vbar = (wt * c["swv"]).groupby(grp).transform("sum") / wt.groupby(grp).transform("sum").replace(0, np.nan)
    c["edge"] = c["swv"] - vbar
    cand = c["p"] >= MIN_USAGE
    ls = np.where(cand & (c["edge"] > 0), c["p"] * c["edge"], -np.inf)
    av = np.where(cand & (c["edge"] < 0), -c["p"] * c["edge"], -np.inf)
    c["_ls"], c["_av"] = ls, av
    look = (c.groupby(keys)["_ls"].rank(ascending=False, method="first") <= 2) & np.isfinite(ls)
    avoid = (c.groupby(keys)["_av"].rank(ascending=False, method="first") <= 2) & np.isfinite(av)
    c["cat"] = np.where(look, "look", np.where(avoid, "avoid", "other"))
    return c


def select_def(c, value, keys):
    c = c.copy(); c["val"] = value
    cand = c["p"] >= MIN_USAGE
    c["_lo"] = np.where(cand, c["val"], np.inf); c["_hi"] = np.where(cand, c["val"], -np.inf)
    throw = (c.groupby(keys)["_lo"].rank(ascending=True, method="first") <= 3) & np.isfinite(c["_lo"])
    avoid = (c.groupby(keys)["_hi"].rank(ascending=False, method="first") <= 1) & np.isfinite(c["_hi"])
    c["cat"] = np.where(avoid, "avoid", np.where(throw, "throw", "other"))
    return c


# =====================================================================
# [A] 2스트라이크·풀카운트 — 파울 가치
# =====================================================================
print("\n[A] 2스트라이크·풀카운트 공격 — 파울 가치(F)를 넣은 순위 vs 넣지 않은 순위")
lgn = ns["lgBk"].reset_index()
Fb = {}
for b, g in lgn.groupby("bucket"):
    den = (g["n"] * (g["whiff"] + g["bip"])).sum()
    Fb[b] = (g["n"] * g["dmg"]).sum() / den if den > 0 else 0.0
print("  F(파울 가치) — " + ", ".join(f"{b} {Fb[b]:.3f}" for b in sorted(TWO_STRIKE)))
c2 = ctx[ctx["bucket"].isin(TWO_STRIKE)].copy()
mm = metrics(c2, True)
dec = mm["whiff"] + mm["bip"]
foul = np.maximum(0, mm["swing"] - dec)
F = c2["bucket"].map(Fb).to_numpy()
with_foul = select_off(c2, (mm["dmg"] + foul * F) / np.maximum(dec + foul, 0.03), dec + foul, KEY)
no_foul = select_off(c2, mm["dmg"] / np.maximum(dec, 0.03), dec, KEY)
t2 = test[test["bucket"].isin(TWO_STRIKE)].copy()
t2["dec_a"] = (t2["whiff"] + t2["bip"]).astype(float)
t2["foul_a"] = np.maximum(0, t2["swing"] - t2["dec_a"])
t2["xw_dec"] = np.where(t2["dec_a"] > 0, t2["xw_bip"], 0.0)
t2["F"] = t2["bucket"].map(Fb)
t2["xwF"] = t2["xw_dec"] + t2["foul_a"] * t2["F"]
t2["den1"] = t2["dec_a"] + t2["foul_a"]
ag2 = t2.groupby(KEY + ["pitch_type"]).agg(dec=("dec_a", "sum"), xw=("xw_dec", "sum"), xwF=("xwF", "sum"), den1=("den1", "sum")).reset_index()
print("  비교 지표              노릴 공 − 참을 공 차이 ± 1σ (타자 부트스트랩)")
for label, sel in (("파울 가치 넣음(앱)", with_foul), ("파울 가치 없음", no_foul)):
    s = sel.merge(ag2, on=KEY + ["pitch_type"], how="left").fillna({"dec": 0, "xw": 0, "xwF": 0, "den1": 0})
    a1 = boot_gap(s, "batter", "xwF", "den1", "look", "avoid"); a2 = boot_gap(s, "batter", "xw", "dec", "look", "avoid")
    print(f"  {label:<18} 파울 포함 스윙당 {a1[0]-a1[1]:+.4f} ± {a1[2]:.4f}   결과 스윙당 {a2[0]-a2[1]:+.4f} ± {a2[2]:.4f}   (노릴 공 {int(s[s.cat=='look']['dec'].sum()):,} · 참을 공 {int(s[s.cat=='avoid']['dec'].sum()):,} 결과 스윙)")
j = with_foul[KEY + ["pitch_type", "cat"]].merge(no_foul[KEY + ["pitch_type", "cat"]], on=KEY + ["pitch_type"], suffixes=("_f", "_n"))
print(f"  두 방식이 다르게 고른 구종 비율: {(j['cat_f'] != j['cat_n']).mean():.1%}")

# =====================================================================
# [B] 주자·아웃 상황 보정
# =====================================================================
print("\n[B] 주자·아웃 상황 보정 — 상황 보정을 넣은 순위 vs 넣지 않은 순위 (상황 보정이 0이 아닌 상태만)")
DATA = HERE.parent / "data"
sv = pd.read_csv(DATA / "situation_values.csv")
lc = pd.read_csv(DATA / "league_constants.csv").set_index("name")["value"]
scale, gb_out, air_out = float(lc["woba_scale"]), float(lc["gb_out_frac"]), float(lc["air_out_frac"])
neutral = sv.groupby("cls").apply(lambda g: (g["run_value"] * g["n"]).sum() / g["n"].sum(), include_groups=False)
D = {}
for r in sv.itertuples():
    D.setdefault((r.outs, r.b1, r.b2, r.b3), {})[r.cls] = r.run_value
def deltas(o, b1, b2, b3):
    s = D.get((o, b1, b2, b3))
    if s is None:
        return (0.0, 0.0, 0.0)
    d = {c: (s[c] - neutral.get(c, 0.0)) if c in s else 0.0 for c in ("K", "GB_out", "AIR_out")}
    lt2 = o < 2
    if not (b1 and lt2): d["GB_out"] = 0.0
    if not (b2 or b1 or b3) or not lt2: d["K"] = 0.0
    if not (b3 and lt2): d["AIR_out"] = 0.0
    return (d["K"], d["GB_out"], d["AIR_out"])
DK = np.zeros(24); DG = np.zeros(24); DA = np.zeros(24)
for o in range(3):
    for b1 in (0, 1):
        for b2 in (0, 1):
            for b3 in (0, 1):
                i = o * 8 + b1 * 4 + b2 * 2 + b3
                DK[i], DG[i], DA[i] = deltas(o, b1, b2, b3)
if not {"outs_when_up", "on_1b", "on_2b", "on_3b"}.issubset(test.columns):
    print("  (outs_when_up/on_1b/on_2b/on_3b 열이 없어 [B]를 건너뜁니다)")
else:
    tt = test.copy()
    tt["state"] = (tt["outs_when_up"].fillna(0).astype(int).clip(0, 2) * 8 + tt["on_1b"].notna().astype(int) * 4 + tt["on_2b"].notna().astype(int) * 2 + tt["on_3b"].notna().astype(int))
    tt = tt[(DK[tt["state"]] != 0) | (DG[tt["state"]] != 0) | (DA[tt["state"]] != 0)].copy()
    tt["dK"], tt["dG"], tt["dA"] = DK[tt["state"]], DG[tt["state"]], DA[tt["state"]]
    tt["situ_a"] = scale * (tt["k_end"] * tt["dK"] + tt["gb"] * gb_out * tt["dG"] + tt["air"] * air_out * tt["dA"])
    tt["dec_a"] = (tt["whiff"] + tt["bip"]).astype(float)
    tt["xw_dec"] = np.where(tt["dec_a"] > 0, tt["xw_bip"], 0.0)
    tt["comb_dec"] = tt["xw_dec"] + tt["situ_a"]
    tt["comb_all"] = tt["xw_bip"] + tt["situ_a"]
    SK = KEY + ["state"]
    agS = tt.groupby(SK + ["pitch_type"]).agg(dec=("dec_a", "sum"), comb_dec=("comb_dec", "sum"), comb_all=("comb_all", "sum"), npit=("w", "size")).reset_index()
    ts = tt.groupby(SK).size().reset_index(name="cn")
    if len(ts) > 600000:
        ts = ts.sample(600000, random_state=1)
    cs = ts.merge(ctx[KEY + ["pitch_type", "p"]], on=KEY)
    print(f"  상황 보정이 있는 상태의 문맥 {len(ts):,}개 · 구종 행 {len(cs):,}")
    ms = metrics(cs, True)
    st = cs["state"].to_numpy()
    situ = scale * (ms["k"] * DK[st] + ms["gb"] * gb_out * DG[st] + ms["air"] * air_out * DA[st])
    decS = ms["whiff"] + ms["bip"]
    # 공격은 비-2스트라이크만(2스트라이크는 [A]의 파울 가치가 따로 있음)
    mo = ~cs["bucket"].isin(TWO_STRIKE).to_numpy()
    co = cs[mo]
    off_with = select_off(co, (ms["dmg"][mo] + situ[mo]) / np.maximum(decS[mo], 0.03), decS[mo], SK)
    off_wo = select_off(co, ms["dmg"][mo] / np.maximum(decS[mo], 0.03), decS[mo], SK)
    def_with = select_def(cs, ms["dmg"] + situ, SK)
    def_wo = select_def(cs, ms["dmg"], SK)
    print("  공격 — 노릴 공 − 참을 공 차이 (타구 질 + 상황 가치, 결과 스윙당; 클수록 좋음)")
    for label, sel in (("상황 보정 넣음(앱)", off_with), ("상황 보정 없음", off_wo)):
        s = sel.merge(agS, on=SK + ["pitch_type"], how="left").fillna({"dec": 0, "comb_dec": 0, "comb_all": 0, "npit": 0})
        a = boot_gap(s, "batter", "comb_dec", "dec", "look", "avoid")
        print(f"    {label:<16} {a[0]-a[1]:+.4f} ± {a[2]:.4f}   (노릴 공 {a[0]:.4f} · 참을 공 {a[1]:.4f})")
    j = off_with[SK + ["pitch_type", "cat"]].merge(off_wo[SK + ["pitch_type", "cat"]], on=SK + ["pitch_type"], suffixes=("_s", "_n"))
    print(f"    두 방식이 다르게 고른 구종 비율 {(j['cat_s'] != j['cat_n']).mean():.1%}")
    print("  수비 — 던질 공 − 피할 공 차이 (투구당 타구 질 + 상황 가치; 음수일수록 좋음)")
    for label, sel in (("상황 보정 넣음(앱)", def_with), ("상황 보정 없음", def_wo)):
        s = sel.merge(agS, on=SK + ["pitch_type"], how="left").fillna({"dec": 0, "comb_dec": 0, "comb_all": 0, "npit": 0})
        a = boot_gap(s, "pitcher", "comb_all", "npit", "throw", "avoid")
        print(f"    {label:<16} {a[0]-a[1]:+.5f} ± {a[2]:.5f}   (던질 공 {a[0]:.5f} · 피할 공 {a[1]:.5f})")
    j = def_with[SK + ["pitch_type", "cat"]].merge(def_wo[SK + ["pitch_type", "cat"]], on=SK + ["pitch_type"], suffixes=("_s", "_n"))
    print(f"    두 방식이 다르게 고른 구종 비율 {(j['cat_s'] != j['cat_n']).mean():.1%}")

# =====================================================================
# [C] 카운트 구간별 정확도 (개인화, 앱)
# =====================================================================
print("\n[C] 카운트 구간별 — 53번 결과를 구간으로 쪼갬")
ro, rd = ns["res_off"]["개인화(앱)"], ns["res_def"]["개인화(앱)"]
print("  구간         공격: 노릴−참을(스윙당)        수비: 던질−피할(투구당 피해)")
for b in BUCKETS:
    left = right = "-"
    so = ro[ro["bucket"] == b]
    if len(so) and so.loc[so.cat == "look", "dec"].sum() >= 1500 and so.loc[so.cat == "avoid", "dec"].sum() >= 1500:
        a = boot_gap(so, "batter", "xw", "dec", "look", "avoid"); left = f"{a[0]-a[1]:+.3f} ± {a[2]:.3f}"
    sd = rd[rd["bucket"] == b]
    if len(sd) and sd.loc[sd.cat == "throw", "npit"].sum() >= 3000 and sd.loc[sd.cat == "avoid", "npit"].sum() >= 3000:
        a = boot_gap(sd, "pitcher", "dmg_sum", "npit", "throw", "avoid"); right = f"{a[0]-a[1]:+.4f} ± {a[2]:.4f}"
    print(f"  {b:<11} {left:<30} {right}")
print("\n끝. (공격은 양수, 수비는 음수여야 앱 순위가 맞음. 2스트라이크·풀카운트 공격은 [A]에서 파울 가치 포함 지표로 따로 본다.)")
