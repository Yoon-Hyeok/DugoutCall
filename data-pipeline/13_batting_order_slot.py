"""
타자별 최다 출전 타순(1~9번) 추정
------------------------------------------------------------
Statcast에는 타순 정보가 직접 없지만, 원리상 유도할 수 있습니다:
"경기당 타격팀"의 맨 처음 9명의 서로 다른 타자가 등장한 순서 = 그 경기의 1~9번 타순입니다
(타순은 9명을 돌면서 순환하니, 그 경기에서 각 타자가 처음 등장한 순서만 보면 됩니다.
대타로 나중에 들어온 선수는 애초에 "처음 9명"에 안 들어가서 자연히 제외됩니다).

이걸 2023~2026 전체 경기에 대해 계산하되, 최근 시즌 경기일수록 큰 가중치(season_weighting.SEASON_WEIGHTS)를
줘서 선수별로 어느 타순에 가장 많이 섰는지(가중 최빈값)를 뽑습니다. 타순별 횟수(slot1~9)와 total_starts는
가중치 없는 실제 선발 경기 수입니다.

    pip install pybaseball pandas pyarrow

실행:
    python 13_batting_order_slot.py

추가로, 그 경기에서 상대 팀 선발 투수의 투구손(L/R)별로 따로 집계합니다. 선발이 좌투인 날과 우투인 날 감독이 타순을 바꾸는
경우(플래툰)를 반영하기 위해서이며, 같은 컬럼이 L_*, R_* 접두어로 추가됩니다(L_total_starts, L_most_common_slot, L_slot1..9 등).

산출물:
    batter_lineup_slot.csv   (batter_id, name, most_common_slot(가중 최빈), games_at_most_common(그 타순 실제 경기 수),
                               total_starts(실제 선발 경기 수), weighted_starts(가중 합), slot1..slot9 각 타순에 선 실제 경기 수)
"""

import pandas as pd
import pybaseball as pb
from season_weighting import load_combined_statcast

pb.cache.enable()

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()

# 타격팀 = 이닝 초면 원정팀, 말이면 홈팀
df["bat_home"] = (df["inning_topbot"].str.lower() == "bot").astype(int)
df["batting_team"] = df["home_team"].where(df["bat_home"] == 1, df["away_team"])

# 타석 단위로 축약 (각 타석의 "첫 투구"만 있으면 됨 - 그 타석이 그 경기에서 이 타자의 몇 번째 첫 등장인지가 중요)
df = df.sort_values(["game_pk", "batting_team", "at_bat_number", "pitch_number"])

# 각 (경기, 타격팀) 안에서, 각 타자가 그 경기 그 팀에서 "처음" 등장한 타석만 남김 (경기의 시즌 가중치도 함께)
# 상대 선발의 투구손: 그 경기에서 이 타격팀을 처음 상대한 투수(첫 타석의 투수)의 투구손
opp_hand = (df.groupby(["game_pk", "batting_team"]).first()["p_throws"]).rename("opp_hand").reset_index()
first_pa = df.groupby(["game_pk", "batting_team", "batter"], as_index=False).agg(
    at_bat_number=("at_bat_number", "min"), season_weight=("season_weight", "first"))
first_pa = first_pa.merge(opp_hand, on=["game_pk", "batting_team"], how="left")
first_pa = first_pa.sort_values(["game_pk", "batting_team", "at_bat_number"])

# 그 (경기, 팀) 안에서 등장 순서 = 타순 슬롯 (1부터). 9번을 넘어가면 대타 등으로 나중에 들어온 선수이므로 제외.
first_pa["slot"] = first_pa.groupby(["game_pk", "batting_team"]).cumcount() + 1
starters = first_pa[first_pa["slot"] <= 9].copy()

print(f"경기x타격팀 조합: {first_pa.groupby(['game_pk','batting_team']).ngroups}, 그중 선발 라인업으로 잡힌 표본: {len(starters)}")

SLOTS = [f"slot{i}" for i in range(1, 10)]


def slot_table(values, src=None):
    src = starters if src is None else src
    t = src.pivot_table(index="batter", columns="slot", values=values, aggfunc="sum" if values == "season_weight" else "count", fill_value=0)
    t.columns = [f"slot{int(c)}" for c in t.columns]
    for c in SLOTS:
        if c not in t.columns:
            t[c] = 0
    return t[SLOTS]


# 실제 경기 수(가중치 없음)와 가중 경기 수
pivot = slot_table("game_pk")
weighted = slot_table("season_weight")

pivot["total_starts"] = pivot.sum(axis=1)
pivot["weighted_starts"] = weighted.sum(axis=1).round(2)
pivot["most_common_slot"] = weighted.idxmax(axis=1).str.replace("slot", "").astype(int)      # 가중 최빈
pivot["games_at_most_common"] = pivot.apply(lambda r: r[f"slot{int(r['most_common_slot'])}"], axis=1)

MIN_STARTS = 10   # 실제 선발 경기 수 기준

# 상대 선발 투구손별 집계 (L_*, R_*)
for hand in ("L", "R"):
    sub = starters[starters["opp_hand"] == hand]
    if len(sub) == 0:
        continue
    cnt = slot_table("game_pk", sub); wt = slot_table("season_weight", sub)
    h = pd.DataFrame(index=pivot.index)
    cnt = cnt.reindex(pivot.index, fill_value=0); wt = wt.reindex(pivot.index, fill_value=0)
    pivot[f"{hand}_total_starts"] = cnt.sum(axis=1)
    pivot[f"{hand}_most_common_slot"] = wt.idxmax(axis=1).str.replace("slot", "").astype(int)
    pivot[f"{hand}_games_at_most_common"] = [cnt.at[i, f"slot{m}"] for i, m in zip(cnt.index, pivot[f"{hand}_most_common_slot"])]
    for c in SLOTS:
        pivot[f"{hand}_{c}"] = cnt[c]
pivot = pivot[pivot["total_starts"] >= MIN_STARTS].reset_index()

# 이름 붙이기
ids = pivot["batter"].astype(int).tolist()
lookup = pb.playerid_reverse_lookup(ids, key_type="mlbam")
lookup["name"] = lookup["name_last"].str.title() + ", " + lookup["name_first"].str.title()
pivot = pivot.merge(lookup[["key_mlbam", "name"]], left_on="batter", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])
pivot = pivot.rename(columns={"batter": "batter_id"})

cols = ["batter_id", "name", "most_common_slot", "games_at_most_common", "total_starts", "weighted_starts"] + SLOTS
for hand in ("L", "R"):
    if f"{hand}_total_starts" in pivot.columns:
        cols += [f"{hand}_total_starts", f"{hand}_most_common_slot", f"{hand}_games_at_most_common"] + [f"{hand}_{c}" for c in SLOTS]
out = pivot[cols].sort_values("total_starts", ascending=False)
out.to_csv("batter_lineup_slot.csv", index=False)

print("저장됨: batter_lineup_slot.csv", out.shape)
print("\n타순별 최다 배치 인원 수:")
print(out["most_common_slot"].value_counts().sort_index())
print("\n예시 (표본 많은 순 15명):")
print(out.head(15).to_string(index=False))
