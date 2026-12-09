"""
투수 보직(선발/마무리/중간계투) 분류 — 날짜 기반 지수감쇠 + 소화력 기준판
------------------------------------------------------------
이전 버전 문제: "등판의 절반 이상이 선발"이기만 하면 바로 "선발"로 분류했는데,
이러면 오프너(1이닝만 던지고 내려가는)나 부상 대체로 2~3번 스팟 선발 나온
투수까지 "선발"로 잡혀버립니다. 실제 5인 로테이션급 선발은:
  1) 최근에 실제로 여러 번(가중 등판 3회 이상) 선발로 나왔고
  2) 선발로 나왔을 때 평균 투구수가 충분히 많아야(이닝을 실제로 소화해야) 함
이 두 조건을 추가했습니다. 평균 투구수는 "그 선발 등판에서 던진 총 투구수"의
가중평균이고, 50구 미만이면 사실상 오프너/롱맨이지 로테이션 선발이 아니라고 봅니다.

    pip install pybaseball pandas

실행:
    python 09_pitcher_roles_recency.py

산출물:
    pitcher_roles.csv   (mlbam_id, name, appearances, starts, finishes, avg_pitches_per_start, role)
"""
import pandas as pd
import pybaseball as pb
from season_weighting import load_combined_statcast

pb.cache.enable()

HALFLIFE_DAYS = 120      # 46번 백테스트: 30~270일 중 120일이 이후 21일 실제 보직 적중도 최고 (60일은 시즌 초 선발을 놓침). 바꾸면 46번으로 다시 확인
MIN_STARTS_W = 3.0       # 가중 선발 횟수 최소 (스팟 선발 1~2회로 "선발" 되는 것 방지)
MIN_PITCHES_PER_START = 50  # 선발 등판당 평균 투구수 최소 (오프너/롱맨 제외, 로테이션 선발은 보통 80~100+)
MIN_CLOSER_APP_W = 8.0
MIN_SAVE_ENTRY_W = 3.0       # 마무리: 세이브 상황 등판(9회+ 등판 시작, 1~3점 앞섬) 가중 횟수 최소. 48번 백테스트: '마지막 투수 비율'만 쓸 때보다 F1 0.53 → 0.68

df = load_combined_statcast()
df["game_date"] = pd.to_datetime(df["game_date"])
latest = df["game_date"].max()
df["recency_weight"] = 0.5 ** ((latest - df["game_date"]).dt.days / HALFLIFE_DAYS)
print(f"기준일: {latest.date()}, half-life {HALFLIFE_DAYS}일")

df["bat_home"] = (df["inning_topbot"].str.lower() == "bot").astype(int)
df["fielding_team"] = df["away_team"].where(df["bat_home"] == 1, df["home_team"])

df = df.sort_values(["game_pk", "fielding_team", "at_bat_number", "pitch_number"])
grp = df.groupby(["game_pk", "fielding_team"])
df["is_first_pitch_of_team_game"] = grp.cumcount() == 0
df["is_last_pitch_of_team_game"] = grp.cumcount(ascending=False) == 0

# ------------------------- 선발 등판당 실제 투구수(소화력) -------------------------
# "그 경기에서 이 투수가 선발이었는지"를 먼저 표시한 뒤, (game_pk, pitcher) 단위로 총 투구수를 셈
df = df.sort_values(["game_pk", "pitcher", "at_bat_number", "pitch_number"])
df["pitch_num_in_game"] = df.groupby(["game_pk", "pitcher"]).cumcount() + 1
starter_games_df = df.loc[df["is_first_pitch_of_team_game"], ["game_pk", "pitcher"]].drop_duplicates()
starter_games_df["is_starter_game"] = True
df = df.merge(starter_games_df, on=["game_pk", "pitcher"], how="left")
df["is_starter_game"] = df["is_starter_game"].fillna(False)

start_outings = df[df["is_starter_game"]].groupby(["game_pk", "pitcher"]).agg(
    total_pitches=("pitch_num_in_game", "max"),
    recency_weight=("recency_weight", "first"),
).reset_index()

pitches_per_start = start_outings.groupby("pitcher").apply(
    lambda g: (g["total_pitches"] * g["recency_weight"]).sum() / g["recency_weight"].sum()
).rename("avg_pitches_per_start")

# ------------------------- 등판/선발/피니셔 횟수 (가중치 적용) -------------------------
games = df.drop_duplicates(["game_pk", "pitcher"])[["game_pk", "pitcher", "recency_weight"]]
starts_games = df[df["is_first_pitch_of_team_game"]].drop_duplicates(["game_pk", "pitcher"])[["game_pk", "pitcher", "recency_weight"]]
finishes_games = df[df["is_last_pitch_of_team_game"]].drop_duplicates(["game_pk", "pitcher"])[["game_pk", "pitcher", "recency_weight"]]

# 세이브 상황 등판: 등판 첫 투구 시점이 9회 이후이고 수비 팀이 1~3점 앞섬 (df 는 위에서 (game_pk, pitcher, at_bat_number, pitch_number) 순으로 정렬됨)
entries = df.drop_duplicates(["game_pk", "pitcher"])[["game_pk", "pitcher", "recency_weight", "inning", "fld_score", "bat_score"]].copy()
_diff = pd.to_numeric(entries["fld_score"], errors="coerce") - pd.to_numeric(entries["bat_score"], errors="coerce")
entries["save_entry"] = (pd.to_numeric(entries["inning"], errors="coerce") >= 9) & (_diff >= 1) & (_diff <= 3)
save_entries = entries[entries["save_entry"]].groupby("pitcher")["recency_weight"].sum().rename("save_entry_w")

appearances = games.groupby("pitcher")["recency_weight"].sum().rename("appearances_w")
starts = starts_games.groupby("pitcher")["recency_weight"].sum().rename("starts_w")
finishes = finishes_games.groupby("pitcher")["recency_weight"].sum().rename("finishes_w")
appearances_raw = games.groupby("pitcher").size().rename("appearances")
starts_raw = starts_games.groupby("pitcher").size().rename("starts")
finishes_raw = finishes_games.groupby("pitcher").size().rename("finishes")

roles = pd.concat([appearances, starts, finishes, save_entries, appearances_raw, starts_raw, finishes_raw, pitches_per_start], axis=1).fillna(0).reset_index()
roles["start_rate"] = roles["starts_w"] / roles["appearances_w"]
roles["finish_rate"] = roles["finishes_w"] / roles["appearances_w"]

def classify(row):
    is_real_starter = (
        row["start_rate"] >= 0.5
        and row["starts_w"] >= MIN_STARTS_W
        and row["avg_pitches_per_start"] >= MIN_PITCHES_PER_START
    )
    if is_real_starter:
        return "선발"
    if row["appearances_w"] >= MIN_CLOSER_APP_W and row["finish_rate"] >= 0.4 and row["save_entry_w"] >= MIN_SAVE_ENTRY_W:
        return "마무리"
    return "중간계투"

roles["role"] = roles.apply(classify, axis=1)
roles = roles[roles["appearances_w"] >= 1.5]

ids = roles["pitcher"].astype(int).tolist()
lookup = pb.playerid_reverse_lookup(ids, key_type="mlbam")
lookup["name"] = lookup["name_last"].str.title() + ", " + lookup["name_first"].str.title()
roles = roles.merge(lookup[["key_mlbam", "name"]], left_on="pitcher", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])
roles = roles.rename(columns={"pitcher": "mlbam_id"})

out = roles[["mlbam_id", "name", "appearances", "starts", "finishes", "avg_pitches_per_start", "role"]].sort_values("appearances", ascending=False)
out["avg_pitches_per_start"] = out["avg_pitches_per_start"].round(1)
out.to_csv("pitcher_roles.csv", index=False)
print("\n저장됨: pitcher_roles.csv", out.shape)
print(out["role"].value_counts())
print("\n선발로 분류된 투수들의 평균 투구수/선발 분포:")
print(out[out["role"] == "선발"]["avg_pitches_per_start"].describe())
