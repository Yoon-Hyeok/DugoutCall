"""
선수별 소속팀 매핑 — "가장 최근에 뛴 팀" 기준 (트레이드 반영)
------------------------------------------------------------
이전 버전은 한 시즌 안에서 가장 많이 출전한 팀(최빈값)을 썼습니다.
4개 시즌(2023~2026)을 합치면 과거 시즌에 오래 있었던 팀이 최빈값이 되어
최근에 트레이드된 선수의 소속팀이 틀리게 나올 수 있어서, 이번엔 각 선수의
가장 최근 경기 날짜(game_date)에 뛴 팀을 그대로 소속팀으로 씁니다.

    pip install pybaseball pandas pyarrow

실행:
    python 02_team_assignment_recent.py

산출물:
    player_teams.csv   (컬럼: mlbam_id, team, last_game_date, appearances)
"""
import pandas as pd
from season_weighting import load_combined_statcast

df = load_combined_statcast()
df = df.dropna(subset=["inning_topbot", "home_team", "away_team", "game_date"])

is_top = df["inning_topbot"].str.lower().eq("top")
pitcher_team = df["home_team"].where(is_top, df["away_team"])
batter_team = df["away_team"].where(is_top, df["home_team"])

pitcher_rows = pd.DataFrame({"mlbam_id": df["pitcher"], "team": pitcher_team, "game_date": df["game_date"]})
batter_rows = pd.DataFrame({"mlbam_id": df["batter"], "team": batter_team, "game_date": df["game_date"]})
all_rows = pd.concat([pitcher_rows, batter_rows], ignore_index=True)

# 선수별 출전 횟수(참고용)도 같이 집계
appearances = all_rows.groupby(["mlbam_id", "team"]).size().reset_index(name="appearances")

# 선수별로 가장 최근 game_date에 해당하는 행을 소속팀으로 확정
all_rows = all_rows.sort_values("game_date")
latest = all_rows.drop_duplicates("mlbam_id", keep="last").rename(columns={"game_date": "last_game_date"})

# 그 시점 팀에서의 누적 출전 횟수를 붙임 (여러 팀을 거친 선수의 참고 정보)
latest = latest.merge(appearances, on=["mlbam_id", "team"], how="left")
latest = latest.sort_values("mlbam_id")[["mlbam_id", "team", "last_game_date", "appearances"]]

latest.to_csv("player_teams.csv", index=False)
print("저장됨: player_teams.csv", latest.shape)
print(latest["team"].value_counts())

# 참고: 시즌 중 트레이드돼서 소속팀이 바뀐 선수 수 확인
multi_team = appearances.groupby("mlbam_id")["team"].nunique()
n_traded = (multi_team > 1).sum()
print(f"\n2개 이상 팀에서 뛴 선수: {n_traded}명 (전부 '가장 최근 팀'으로 통일됨)")
