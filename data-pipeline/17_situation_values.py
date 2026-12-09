"""
주자·아웃 상황별 타석 결과의 득점 가치 (득점 기대값 RE24 기반)
------------------------------------------------------------
앱은 이 표로 "1사 1루에서는 땅볼(병살)이 투수에게 더 값지다", "3루 주자 + 1사 미만에서는 뜬공이 위험하다" 같은 상황 보정을 계산합니다.

계산:
  1) 각 타석 시작 시점의 (아웃, 1·2·3루 주자) 상태에서 이닝 끝까지 나온 득점의 평균 = 득점 기대값 RE
  2) 타석 하나의 가치 = (그 타석에서 난 득점) + RE(다음 상태) − RE(현재 상태)   (3아웃이면 RE(다음)=0)
  3) 결과 종류(class)별로 상태마다 평균 → situation_values.csv
결과 종류: K(삼진), BB(볼넷·사구), GB_out(땅볼 아웃), AIR_out(뜬공·라인드라이브·팝업 아웃), HIT(1~3루타), HR
산출물
  situation_values.csv : outs, b1, b2, b3, cls, n, run_value
  league_constants.csv : name, value  (wOBA 스케일, 땅볼/뜬공 인플레이 중 아웃 비율 등)

    python 17_situation_values.py
"""
import numpy as np
import pandas as pd
from season_weighting import load_combined_statcast

WOBA_SCALE = 1.2    # 득점(runs) → wOBA 단위 환산: wOBA 차이 ≈ 득점 차이 × 1.2 (리그 평균 근사)

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"])
pa = df.groupby(["game_pk", "at_bat_number"]).tail(1).copy()
pa = pa[pa["events"].notna()].copy()
pa["half"] = pa["inning_topbot"].astype(str).str.lower()
pa = pa.sort_values(["game_pk", "inning", "half", "at_bat_number"])
pa["b1"] = pa["on_1b"].notna().astype(int)
pa["b2"] = pa["on_2b"].notna().astype(int)
pa["b3"] = pa["on_3b"].notna().astype(int)
pa["outs"] = pa["outs_when_up"].astype(int)

grp = pa.groupby(["game_pk", "inning", "half"])
pa["runs_on_pa"] = (pa["post_bat_score"] - pa["bat_score"]).clip(lower=0)
# 이닝 끝까지 난 득점 = 이닝 마지막 타석의 post_bat_score − 이 타석 시작 시점의 bat_score
pa["runs_to_end"] = grp["post_bat_score"].transform("max") - pa["bat_score"]
re = pa.groupby(["outs", "b1", "b2", "b3"])["runs_to_end"].mean().rename("re").reset_index()
re_map = {(r.outs, r.b1, r.b2, r.b3): r.re for r in re.itertuples()}

# 다음 타석의 상태 (같은 이닝 안에서). 없으면 이닝 종료 → RE=0
for c in ["outs", "b1", "b2", "b3"]:
    pa["next_" + c] = grp[c].shift(-1)
pa["re_now"] = [re_map.get((o, a, b, c), np.nan) for o, a, b, c in zip(pa.outs, pa.b1, pa.b2, pa.b3)]
nxt_ok = pa["next_outs"].notna()
pa["re_next"] = 0.0
idx = pa.index[nxt_ok]
pa.loc[idx, "re_next"] = [re_map.get((int(o), int(a), int(b), int(c)), 0.0)
                          for o, a, b, c in zip(pa.loc[idx, "next_outs"], pa.loc[idx, "next_b1"], pa.loc[idx, "next_b2"], pa.loc[idx, "next_b3"])]
pa["run_value"] = pa["runs_on_pa"] + pa["re_next"] - pa["re_now"]

ev = pa["events"]
bb_type = pa["bb_type"] if "bb_type" in pa.columns else pd.Series(index=pa.index, dtype=object)
cls = pd.Series("OTHER", index=pa.index)
cls[ev.isin(["strikeout", "strikeout_double_play"])] = "K"
cls[ev.isin(["walk", "intent_walk", "hit_by_pitch"])] = "BB"
cls[ev.isin(["single", "double", "triple"])] = "HIT"
cls[ev == "home_run"] = "HR"
out_ev = ev.isin(["field_out", "force_out", "grounded_into_double_play", "double_play", "fielders_choice_out",
                  "sac_fly", "sac_bunt", "sac_fly_double_play", "triple_play"])
cls[out_ev & (bb_type == "ground_ball")] = "GB_out"
cls[out_ev & bb_type.isin(["fly_ball", "line_drive", "popup"])] = "AIR_out"
pa["cls"] = cls
pa = pa[pa["cls"] != "OTHER"].dropna(subset=["re_now"])

sv = pa.groupby(["outs", "b1", "b2", "b3", "cls"])["run_value"].agg(["size", "mean"]).reset_index()
sv.columns = ["outs", "b1", "b2", "b3", "cls", "n", "run_value"]
sv["run_value"] = sv["run_value"].round(4)
sv.to_csv("situation_values.csv", index=False)
print("저장됨: situation_values.csv", sv.shape)

# 리그 상수: 땅볼/공중 인플레이 중 아웃이 되는 비율 (앱이 '인플레이 확률 → 아웃 확률'로 바꿀 때 사용)
bip = df[(df["description"] == "hit_into_play")].copy()
bip_pa = bip[bip["events"].notna()]
out_set = {"field_out", "force_out", "grounded_into_double_play", "double_play", "fielders_choice_out", "sac_fly",
           "sac_bunt", "sac_fly_double_play", "triple_play"}
def out_frac(mask):
    sub = bip_pa[mask]
    return round(float(sub["events"].isin(out_set).mean()), 4) if len(sub) else np.nan
consts = pd.DataFrame([
    {"name": "woba_scale", "value": WOBA_SCALE},
    {"name": "gb_out_frac", "value": out_frac(bip_pa["bb_type"] == "ground_ball")},
    {"name": "air_out_frac", "value": out_frac(bip_pa["bb_type"].isin(["fly_ball", "line_drive", "popup"]))},
])
consts.to_csv("league_constants.csv", index=False)
print("저장됨: league_constants.csv\n", consts.to_string(index=False))
