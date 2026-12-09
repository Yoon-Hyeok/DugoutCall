"""
불펜 등판 기록 + 연투·최근 투구량의 실제 영향
------------------------------------------------------------
앱의 "불펜 가용성"에 쓰는 결과를 Statcast에서 직접 만듭니다 (인터넷 불필요).

rest_effects.csv : 연투/최근 투구량이 구원 투수 성적에 주는 영향 (리그 전체)
   → 앱의 "불펜 가용성"(연속 등판일수를 직접 입력)에서 툴팁 근거로 보여줍니다.
   - 연투일수(consec): 기준일 직전부터 거슬러 올라가 연속으로 등판한 날 수 (0, 1, 2, 3+)
   - 최근 3일 투구수(load3): 기준일 전 3일간 던진 공 수 (0, 1-20, 21-40, 41+)
   - 각 구간에서의 타석별 xwOBA 허용치와 포심·싱커 구속을, 그 투수 본인의 평균과 비교한 차이
     (투수마다 실력이 다르므로 본인 평균 대비) + 표준오차(se). 선발 등판은 제외.
   - 시즌 가중치는 쓰지 않고 4시즌을 동등하게 합쳐 표본을 최대한 확보.
   * 투수 본인 평균에 해당 구간이 포함돼 있어 효과가 약간 0쪽으로 줄어듭니다(보수적).

    python 21_bullpen_usage.py
입력: statcast_raw_*.parquet
산출물: rest_effects.csv
"""
import numpy as np
import pandas as pd
from season_weighting import load_combined_statcast

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
df = df.dropna(subset=["pitcher", "game_pk", "game_date", "at_bat_number"]).copy()
df["game_date"] = pd.to_datetime(df["game_date"])
df["side"] = df["inning_topbot"].str.lower()
df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"])

# 선발 = 그 경기·그 수비팀(side)에서 첫 타자를 상대한 투수
first = df.groupby(["game_pk", "side"])["pitcher"].transform("first")
df["is_starter"] = df["pitcher"] == first

# ---- 투수·경기별 등판 기록
app = df.groupby(["pitcher", "game_pk", "game_date"]).agg(
    pitches=("pitch_number", "size"), bf=("at_bat_number", "nunique"), starter=("is_starter", "max")).reset_index()
app["pitcher"] = app["pitcher"].astype(int)

# ---- 2) 연투·최근 투구량 → 직전 등판 이력 특징 (구원 등판만 평가, 이력에는 선발 등판도 포함)
app = app.sort_values(["pitcher", "game_date"])
feat = {}
for pid, g in app.groupby("pitcher"):
    days = g["game_date"].map(pd.Timestamp.toordinal).to_numpy()
    pit = g["pitches"].to_numpy()
    for i, (d, gp) in enumerate(zip(days, g["game_pk"].to_numpy())):
        c = 0
        s = set(days[:i])
        while (d - 1 - c) in s:
            c += 1
        mask = (days[:i] >= d - 3)
        feat[(pid, gp)] = (c, int(pit[:i][mask].sum()))
app["consec"] = [feat[(p, g)][0] for p, g in zip(app.pitcher, app.game_pk)]
app["load3"] = [feat[(p, g)][1] for p, g in zip(app.pitcher, app.game_pk)]
app["consec_bin"] = np.minimum(app["consec"], 3).astype(str).replace({"3": "3+"})
app["load_bin"] = pd.cut(app["load3"], [-1, 0, 20, 40, 10_000], labels=["0", "1-20", "21-40", "41+"]).astype(str)
rel = app[~app["starter"]][["pitcher", "game_pk", "consec_bin", "load_bin"]]

# ---- 타석별 xwOBA (추정 wOBA, 없으면 실제 wOBA)
pa = df.groupby(["game_pk", "at_bat_number"]).tail(1)
pa = pa[pa["events"].notna()].copy()
pa["xw"] = pa["estimated_woba_using_speedangle"].where(pa["estimated_woba_using_speedangle"].notna(), pa["woba_value"])
pa = pa.dropna(subset=["xw"])
pa["pitcher"] = pa["pitcher"].astype(int)
pa = pa.merge(rel, on=["pitcher", "game_pk"], how="inner")      # 구원 등판 타석만
pa["res"] = pa["xw"] - pa.groupby("pitcher")["xw"].transform("mean")
pa = pa[pa.groupby("pitcher")["xw"].transform("size") >= 30]    # 표본 너무 적은 투수 제외

fb = df[df["pitch_type"].isin(["FF", "SI"]) & df["release_speed"].notna()].copy()
fb["pitcher"] = fb["pitcher"].astype(int)
fb = fb.merge(rel, on=["pitcher", "game_pk"], how="inner")
fb["res"] = fb["release_speed"] - fb.groupby("pitcher")["release_speed"].transform("mean")
fb = fb[fb.groupby("pitcher")["release_speed"].transform("size") >= 100]

rows = []
for dim, col in (("consec", "consec_bin"), ("load3", "load_bin")):
    for b, g in pa.groupby(col):
        f = fb[fb[col] == b]
        rows.append({"dim": dim, "bin": b, "n_pa": len(g), "delta_xwoba": g.res.mean(), "se": g.res.std() / np.sqrt(len(g)),
                     "n_fb": len(f), "delta_velo": f.res.mean() if len(f) else np.nan})
eff = pd.DataFrame(rows)
order = {"0": 0, "1": 1, "2": 2, "3+": 3, "1-20": 1, "21-40": 2, "41+": 3}
eff = eff.sort_values(["dim", "bin"], key=lambda s: s.map(order) if s.name == "bin" else s).round(4)
eff.to_csv("rest_effects.csv", index=False)
print("\n[연투·투구량의 영향] 본인 평균 대비 (xwOBA +는 더 많이 맞음, 구속 −는 느려짐)")
print(eff.to_string(index=False))
sig = eff[(eff.delta_xwoba.abs() > 2 * eff.se)]
print(f"\n통계적으로 뚜렷한(|효과|>2×se) 구간: {len(sig)}개 / {len(eff)}개")
