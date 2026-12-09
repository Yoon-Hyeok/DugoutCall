"""
포괄적 매칭 예측 v4 — 2023~2026 4개 시즌 + 최근 시즌 가중치 반영판
------------------------------------------------------------
기존 버전은 "최신 날짜로부터 며칠 지났는지"로 half-life=30일 가중치를 줬는데,
이걸 여러 시즌(2년 반 이상)에 그대로 적용하면 2023~2024년 데이터가 사실상 0에
가까운 가중치가 되어버립니다(30일 half-life면 1년만 지나도 2^-12 수준).
그래서 이번 버전은 "그 투구가 몇 년도 것인지"로 시즌 단위 가중치(season_weighting.py의
SEASON_WEIGHTS)를 쓰고, 그 안에서는 동일하게 취급합니다.

    pip install pybaseball pandas scikit-learn pyarrow

실행:
    python 05_train_model_weighted.py

산출물:
    batter_profiles2.csv, pitcher_profiles2.csv, pitcher_arsenal.csv, batter_pitchtype.csv,
    bvp_records.csv, park_factors.csv, pitcher_zone.csv, batter_zone.csv, model_params3.json
"""
import json
import numpy as np
import pandas as pd
import pybaseball as pb
from season_weighting import load_combined_statcast

pb.cache.enable()

df = load_combined_statcast()
df = df.dropna(subset=["estimated_woba_using_speedangle"]).copy()
df["game_date"] = pd.to_datetime(df["game_date"])

spin_col = "release_spin_rate" if "release_spin_rate" in df.columns else "release_spin"
has_arm_angle = "arm_angle" in df.columns

# season_weight가 이미 season_weighting.load_combined_statcast()에서 붙어 있음
df["w"] = df["season_weight"]

def wavg(vals, weights):
    vals = np.asarray(vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    mask = ~np.isnan(vals)
    if mask.sum() == 0:
        return np.nan
    return np.average(vals[mask], weights=weights[mask])

df["bat_home"] = (df["inning_topbot"].str.lower() == "bot").astype(int)
df["pitch_home"] = 1 - df["bat_home"]

print("\n시즌별 가중 표본 비중:")
print(df.groupby("season")["w"].sum() / df["w"].sum())

# ------------------------- 파크팩터 -------------------------
league_avg = wavg(df["estimated_woba_using_speedangle"], df["w"])
park_rows = [{"team": t, "factor": round(wavg(g["estimated_woba_using_speedangle"], g["w"]) / league_avg, 4)}
             for t, g in df.groupby("home_team")]
pd.DataFrame(park_rows).to_csv("park_factors.csv", index=False)
print("저장됨: park_factors.csv")

# ------------------------- 투수 구종 레퍼토리 -------------------------
arsenal = df.dropna(subset=["pitch_type"]).groupby(["pitcher", "pitch_type"])["w"].sum().reset_index()
arsenal["pct"] = arsenal["w"] / arsenal.groupby("pitcher")["w"].transform("sum")
arsenal[["pitcher", "pitch_type", "pct"]].round(4).to_csv("pitcher_arsenal.csv", index=False)
print("저장됨: pitcher_arsenal.csv")

# ------------------------- 투수 존 공략 성향 -------------------------
zone_rows = df.dropna(subset=["zone"]).groupby(["pitcher", "zone"])["w"].sum().reset_index()
zone_rows["pct"] = zone_rows["w"] / zone_rows.groupby("pitcher")["w"].transform("sum")
zone_rows[["pitcher", "zone", "pct"]].round(4).to_csv("pitcher_zone.csv", index=False)
print("저장됨: pitcher_zone.csv", zone_rows.shape)

# ------------------------- 타자의 구종별 xwOBA (가중 표본 15 이상) -------------------------
bt_rows = []
for (batter, pt), g in df.dropna(subset=["pitch_type"]).groupby(["batter", "pitch_type"]):
    if g["w"].sum() < 15:
        continue
    bt_rows.append({"batter": batter, "pitch_type": pt, "xwoba": round(wavg(g["estimated_woba_using_speedangle"], g["w"]), 4), "pitches": len(g)})
batter_pitchtype = pd.DataFrame(bt_rows)
batter_pitchtype.to_csv("batter_pitchtype.csv", index=False)
print("저장됨: batter_pitchtype.csv")

# ------------------------- 타자의 존 구역별 타율 + xwOBA -------------------------
HIT_EVENTS = {"single", "double", "triple", "home_run"}
AB_EVENTS = {"single", "double", "triple", "home_run", "field_out", "strikeout", "double_play",
             "grounded_into_double_play", "force_out", "fielders_choice", "fielders_choice_out",
             "field_error", "other_out", "triple_play"}

bz_rows = []
for (batter, zone), g in df.dropna(subset=["zone"]).groupby(["batter", "zone"]):
    if g["w"].sum() < 20:
        continue
    ab_mask = g["events"].isin(AB_EVENTS)
    hit_mask = g["events"].isin(HIT_EVENTS)
    ab_w = g.loc[ab_mask, "w"].sum()
    ba = round(g.loc[hit_mask, "w"].sum() / ab_w, 4) if ab_w >= 5 else np.nan
    bz_rows.append({
        "batter": batter, "zone": zone, "ba": ba,
        "xwoba": round(wavg(g["estimated_woba_using_speedangle"], g["w"]), 4),
        "pitches": len(g), "ab": int(ab_mask.sum()),
    })
batter_zone = pd.DataFrame(bz_rows)
batter_zone.to_csv("batter_zone.csv", index=False)
print("저장됨: batter_zone.csv", batter_zone.shape)

# ------------------------- 타순 회차별 선발 페이드 패널티 -------------------------
ttop_penalty = {}
if "n_thruorder_pitcher" in df.columns:
    tt = df.dropna(subset=["n_thruorder_pitcher"])
    for pid, g in tt.groupby("pitcher"):
        g1 = g[g["n_thruorder_pitcher"] <= 1]
        g3 = g[g["n_thruorder_pitcher"] >= 3]
        if g1["w"].sum() >= 20 and g3["w"].sum() >= 20:
            ttop_penalty[pid] = wavg(g3["estimated_woba_using_speedangle"], g3["w"]) - wavg(g1["estimated_woba_using_speedangle"], g1["w"])

# ------------------------- 상대전적(BvP) — 가중 표본 3 이상 -------------------------
bvp_rows = []
for (b, p), g in df.groupby(["batter", "pitcher"]):
    if g["w"].sum() < 3:
        continue
    bvp_rows.append({"batter": b, "pitcher": p, "xwoba": round(wavg(g["estimated_woba_using_speedangle"], g["w"]), 4), "pa": len(g)})
pd.DataFrame(bvp_rows).to_csv("bvp_records.csv", index=False)
print("저장됨: bvp_records.csv")

# ------------------------- 타자 프로필 -------------------------
b_rows = []
for bid, g in df.groupby("batter"):
    home, away = g[g["bat_home"] == 1], g[g["bat_home"] == 0]
    b_rows.append({
        "mlbam_id": bid,
        "b_ev": wavg(g["launch_speed"], g["w"]),
        "b_la": wavg(g["launch_angle"], g["w"]),
        "b_hardhit": wavg((g["launch_speed"] >= 95).astype(float), g["w"]),
        "b_whiff": wavg((g["description"] == "swinging_strike").astype(float), g["w"]),
        "b_xwoba_overall": wavg(g["estimated_woba_using_speedangle"], g["w"]),
        "b_home_xwoba": wavg(home["estimated_woba_using_speedangle"], home["w"]) if len(home) else np.nan,
        "b_away_xwoba": wavg(away["estimated_woba_using_speedangle"], away["w"]) if len(away) else np.nan,
        "pa": len(g),
    })
batter_profile = pd.DataFrame(b_rows)

# ------------------------- 투수 프로필 -------------------------
p_rows = []
for pid, g in df.groupby("pitcher"):
    home, away = g[g["pitch_home"] == 1], g[g["pitch_home"] == 0]
    row = {
        "mlbam_id": pid,
        "p_velo": wavg(g["release_speed"], g["w"]),
        "p_spin": wavg(g[spin_col], g["w"]),
        "p_ext": wavg(g["release_extension"], g["w"]),
        "p_evallowed": wavg(g["launch_speed"], g["w"]),
        "p_hardhitallowed": wavg((g["launch_speed"] >= 95).astype(float), g["w"]),
        "p_movex": wavg(g["pfx_x"].abs(), g["w"]) if "pfx_x" in g.columns else np.nan,
        "p_movez": wavg(g["pfx_z"], g["w"]) if "pfx_z" in g.columns else np.nan,
        "p_home_xwoba": wavg(home["estimated_woba_using_speedangle"], home["w"]) if len(home) else np.nan,
        "p_away_xwoba": wavg(away["estimated_woba_using_speedangle"], away["w"]) if len(away) else np.nan,
        "p_ttop_penalty": ttop_penalty.get(pid, np.nan),
        "pa": len(g),
    }
    row["p_armangle"] = wavg(g["arm_angle"], g["w"]) if has_arm_angle else np.nan
    p_rows.append(row)
pitcher_profile = pd.DataFrame(p_rows)

# ------------------------- 이름 매핑 -------------------------
b_ids = batter_profile["mlbam_id"].dropna().astype(int).unique().tolist()
p_ids = pitcher_profile["mlbam_id"].dropna().astype(int).unique().tolist()
b_lookup = pb.playerid_reverse_lookup(b_ids, key_type="mlbam")
p_lookup = pb.playerid_reverse_lookup(p_ids, key_type="mlbam")
b_lookup["name"] = b_lookup["name_last"].str.title() + ", " + b_lookup["name_first"].str.title()
p_lookup["name"] = p_lookup["name_last"].str.title() + ", " + p_lookup["name_first"].str.title()
batter_profile = batter_profile.merge(b_lookup[["key_mlbam", "name"]], left_on="mlbam_id", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])
pitcher_profile = pitcher_profile.merge(p_lookup[["key_mlbam", "name"]], left_on="mlbam_id", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])

# 최소 PA 기준(가중 표본 기준 아님 -> 실제 행 수 기준). 44번 백테스트: 40:60은 80:120과 정확도 차이 없음(A) 또는 약간 정확(B).
# 앱 데이터에 없는 선수(시즌 중 콜업 등)를 줄이려고 80:120 -> 40:60으로 낮춤. 주의: 프로필 값(타구속도·xwOBA 등)은 수축 없이 가중 평균 그대로라 표본이 적은 선수는 값이 튈 수 있음.
MIN_BATTER_PA, MIN_PITCHER_PA = 40, 60
batter_profile = batter_profile[batter_profile["pa"] >= MIN_BATTER_PA].round(4)
pitcher_profile = pitcher_profile[pitcher_profile["pa"] >= MIN_PITCHER_PA].round(4)
batter_profile.to_csv("batter_profiles2.csv", index=False)
pitcher_profile.to_csv("pitcher_profiles2.csv", index=False)
print("저장됨: batter_profiles2.csv / pitcher_profiles2.csv")

# ------------------------- 구종 상성 + 존 상성 피처 (타석 단위 병합) -------------------------
bt_pivot = batter_pitchtype.pivot(index="batter", columns="pitch_type", values="xwoba")
ar_pivot = arsenal.pivot(index="pitcher", columns="pitch_type", values="pct").fillna(0)
common_pt = sorted(set(bt_pivot.columns) | set(ar_pivot.columns))
bt_pivot = bt_pivot.reindex(columns=common_pt)
ar_pivot = ar_pivot.reindex(columns=common_pt).fillna(0)
overall_map = batter_profile.set_index("mlbam_id")["b_xwoba_overall"]
bt_filled = bt_pivot.apply(lambda row: row.fillna(overall_map.get(row.name, league_avg)), axis=1)
bt_dict = bt_filled.to_dict(orient="index")
ar_dict = ar_pivot.to_dict(orient="index")

bz_pivot = batter_zone.pivot(index="batter", columns="zone", values="xwoba")
pz_pivot = zone_rows.pivot(index="pitcher", columns="zone", values="pct").fillna(0)
common_z = sorted(set(bz_pivot.columns) | set(pz_pivot.columns))
bz_pivot = bz_pivot.reindex(columns=common_z)
pz_pivot = pz_pivot.reindex(columns=common_z).fillna(0)
bz_filled = bz_pivot.apply(lambda row: row.fillna(overall_map.get(row.name, league_avg)), axis=1)
bz_dict = bz_filled.to_dict(orient="index")
pz_dict = pz_pivot.to_dict(orient="index")

pa_rows_df = df.sort_values("pitch_number").groupby(["game_pk", "at_bat_number"]).tail(1).copy()
unique_pairs = pa_rows_df[["batter", "pitcher"]].drop_duplicates().copy()

def arsenal_score(row):
    bmap, pmap = bt_dict.get(row["batter"]), ar_dict.get(row["pitcher"])
    if bmap is None or pmap is None:
        return np.nan
    return sum(pmap.get(pt, 0) * bmap.get(pt, league_avg) for pt in common_pt)

def zone_score(row):
    bmap, pmap = bz_dict.get(row["batter"]), pz_dict.get(row["pitcher"])
    if bmap is None or pmap is None:
        return np.nan
    return sum(pmap.get(z, 0) * bmap.get(z, league_avg) for z in common_z)

unique_pairs["b_vs_arsenal"] = unique_pairs.apply(arsenal_score, axis=1)
unique_pairs["b_vs_zone"] = unique_pairs.apply(zone_score, axis=1)

pa_rows_df = pa_rows_df.merge(unique_pairs, on=["batter", "pitcher"], how="left")
pa_rows_df = pa_rows_df.merge(batter_profile.rename(columns={"mlbam_id": "batter"}), on="batter", how="left", suffixes=("", "_b"))
pa_rows_df = pa_rows_df.merge(pitcher_profile.rename(columns={"mlbam_id": "pitcher"}), on="pitcher", how="left", suffixes=("", "_p"))
pa_rows_df["platoon"] = (pa_rows_df["stand"] == pa_rows_df["p_throws"]).astype(int)

ALL_FEATURES = ["b_ev", "b_la", "b_hardhit", "b_whiff", "b_vs_arsenal", "b_vs_zone",
                "p_velo", "p_spin", "p_ext", "p_evallowed", "p_hardhitallowed",
                "p_movex", "p_movez", "platoon"]
# 모델에서 제외한 지표: 회귀 계수가 다른 지표보다 1~2자릿수 작아 제거(타자 헛스윙율·스핀레이트·타자 하드히트율은 누수 없는 재학습 후에도 계수가 ≈0) (홀드아웃 비교로 성능 유지 확인함)
DROPPED = {"b_la", "p_movex", "p_movez", "b_whiff", "p_spin", "b_hardhit"}
FEATURES = [f for f in ALL_FEATURES if f not in DROPPED]
TARGET = "estimated_woba_using_speedangle"

# ---- 누수 없는 학습 ----
# 선수 지표(타구속도·구종/존별 xwOBA 등)를 "전체 기간"으로 만든 뒤 같은 타석으로 학습하면 정답이 지표에 섞여
# 계수가 부풀려지고(특히 타자-구종 상성·허용 하드히트율) 미래 예측에서 과신하게 된다(25번 검증: 보정 기울기 0.56).
# 그래서 지표는 앞 구간(50%)으로만 만들고, 계수는 그 뒤 구간의 타석으로 학습한다.
# (앱이 쓰는 선수 프로필 CSV 는 위에서 전체 기간으로 만든 그대로 사용 — 실제 경기에서는 과거 자료가 곧 지표이므로)
import importlib
lk = importlib.import_module("25_model_leakage_check")
assert lk.FEATURES == FEATURES, "25번과 입력 지표 목록이 다릅니다"
scaler, ridge, report = lk.leak_free_fit(df, pa_rows_df, spin_col, FEATURES)

model_params = {
    "features": FEATURES,
    "coef": ridge.coef_.tolist(),
    "intercept": float(ridge.intercept_),
    "mean": scaler.mean_.tolist(),
    "scale": scaler.scale_.tolist(),
    "league_avg_xwoba": float(league_avg),
    "seasons_used": sorted(df["season"].unique().tolist()),
}
with open("model_params3.json", "w", encoding="utf-8") as f:
    json.dump(model_params, f, ensure_ascii=False, indent=2)
from season_weighting import sync_to_data
sync_to_data("model_params3.json")
print("저장됨: model_params3.json")
