"""
백테스트 공통 코드 (28~30번이 사용)
------------------------------------------------------------
- 타석 단위 표(pa) 만들기: 타석의 마지막 투구 행 + 실제 결과(woba_value) + 투수의 그 시점 누적 투구수 + 타순 회차 등
- 시간 구간 나누기: P1(앞 50%) / P2(다음 25%) / P3(마지막 25%) — 25번과 같은 기준(경기 날짜 개수 기준)
"""
import numpy as np
import pandas as pd
from season_weighting import load_combined_statcast

TARGET = "estimated_woba_using_speedangle"


def load_pa(df=None):
    """returns (pitch_df, pa) — pa 는 타석당 한 행 (정규시즌, 결과 있는 타석)"""
    if df is None:
        df = load_combined_statcast()
    if "game_type" in df.columns:
        df = df[df["game_type"] == "R"]
    df = df.copy()
    # 실데이터는 pandas 의 널 허용 정수·실수(Int64/Float64, pd.NA)가 섞여 있어 numpy 연산이 깨지므로 숫자 열을 일반 float 로 통일
    for c in ("woba_value", "woba_denom", TARGET, "launch_speed", "release_speed", "release_extension", "release_spin_rate", "release_spin",
              "outs_when_up", "home_score", "away_score", "bat_score", "fld_score", "at_bat_number", "pitch_number", "inning",
              "season_weight", "batter", "pitcher", "game_pk", "zone"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    for c in ("batter", "pitcher", "game_pk", "at_bat_number", "pitch_number", "inning"):
        if c in df.columns and df[c].notna().all():
            df[c] = df[c].astype("int64")
    df["game_date"] = pd.to_datetime(df["game_date"])
    df = df.sort_values(["game_pk", "at_bat_number", "pitch_number"]).reset_index(drop=True)
    df["bat_home"] = (df["inning_topbot"].astype(str).str.lower() == "bot").astype(int)
    df["batting_team"] = df["home_team"].where(df["bat_home"] == 1, df["away_team"])
    df["fielding_team"] = df["away_team"].where(df["bat_home"] == 1, df["home_team"])
    # 투수의 그 경기 누적 투구수(이 투구 이전까지)
    df["pitches_before"] = df.groupby(["game_pk", "pitcher"]).cumcount()
    # 타석의 마지막 투구 = 결과 행. 투수 누적 투구수는 그 타석 '시작' 시점 값을 쓴다
    first = df.groupby(["game_pk", "at_bat_number"])["pitches_before"].transform("min")
    df["pa_start_pitches"] = first
    pa = df.groupby(["game_pk", "at_bat_number"], sort=False).tail(1).copy()
    pa = pa[pa["events"].notna()] if "events" in pa.columns else pa
    pa["woba"] = np.where(pa["woba_denom"] == 1, pa["woba_value"], np.nan) if "woba_denom" in pa.columns else pa["woba_value"]
    pa = pa[pa["woba"].notna() & pa[TARGET].notna()].copy()
    pa = pa.sort_values(["game_pk", "at_bat_number"]).reset_index(drop=True)
    # 그 투수가 그 타자를 그 경기에서 몇 번째 상대하는가 (앱의 faceCountToday 와 같은 의미)
    pa["face_n"] = pa.groupby(["game_pk", "pitcher", "batter"]).cumcount() + 1
    # 선발 투수 여부: 그 경기에서 그 팀 수비 때 가장 먼저 던진 투수
    first_p = pa.groupby(["game_pk", "fielding_team"])["pitcher"].transform("first")
    pa["is_starter"] = (pa["pitcher"] == first_p)
    return df, pa


def period_cuts(pa):
    dates = np.sort(pa["game_date"].unique())
    return dates[int(len(dates) * 0.50)], dates[int(len(dates) * 0.75)]


def split_periods(x, c1, c2):
    d = x["game_date"]
    return x[d < c1], x[(d >= c1) & (d < c2)], x[d >= c2]
