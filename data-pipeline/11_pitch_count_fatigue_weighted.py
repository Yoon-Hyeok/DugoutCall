"""
투구수 구간별 피로도 — 최근 시즌 가중치 반영판 (보직 분류는 09번 결과 재사용)
------------------------------------------------------------
이전 버전의 문제: 이 스크립트가 보직(선발/마무리/중간계투)을 자체적으로 다시 계산했는데,
그 기준이 09_pitcher_roles_recency.py의 기준과 서로 달랐습니다(예: 마무리를 "팀당 피니셔
비율 1위"로 뽑는 방식 vs "가중 등판 8+ & 피니시율 0.4+" 방식). 그러면 같은 투수가 앱에서는
"마무리"로 표시되는데 투구수 피로도 구간은 "중간계투" 기준으로 계산되는 식의 불일치가 생깁니다.
이번엔 09번이 만든 pitcher_roles.csv를 그대로 읽어서 똑같은 보직을 쓰도록 고쳤습니다
(그래서 이 스크립트보다 09_pitcher_roles_recency.py를 먼저 돌려야 합니다).

    pip install pybaseball pandas

실행:
    python 09_pitcher_roles_recency.py   (먼저)
    python 11_pitch_count_fatigue_weighted.py

산출물:
    pitcher_pitchcount.csv
"""
import pandas as pd
import pybaseball as pb
from season_weighting import load_combined_statcast, wavg

pb.cache.enable()

try:
    role_df = pd.read_csv("pitcher_roles.csv")
except FileNotFoundError:
    raise SystemExit("pitcher_roles.csv가 없습니다. 09_pitcher_roles_recency.py를 먼저 실행하세요.")
role_map = dict(zip(role_df["mlbam_id"], role_df["role"]))

raw = load_combined_statcast()
raw["bat_home"] = (raw["inning_topbot"].str.lower() == "bot").astype(int)
raw["fielding_team"] = raw["away_team"].where(raw["bat_home"] == 1, raw["home_team"])

# 누적 투구수는 "그 경기 그 투수"별로 세는 것이라 여러 시즌을 합쳐도 섞이지 않음 (game_pk가 시즌별로 고유)
raw = raw.sort_values(["game_pk", "pitcher", "at_bat_number", "pitch_number"])
raw["pitch_num_in_game"] = raw.groupby(["game_pk", "pitcher"]).cumcount() + 1

pa_all = raw.sort_values("pitch_number").groupby(["game_pk", "at_bat_number"]).tail(1).copy()

# ------------------------- 투구수 구간별 가중 xwOBA (보직은 09번 결과 그대로 사용) -------------------------
pa = pa_all.dropna(subset=["estimated_woba_using_speedangle"]).copy()
pa["role"] = pa["pitcher"].map(role_map)
pa = pa.dropna(subset=["role"])  # 09번 표본 기준을 못 넘긴 투수는 여기서도 제외해서 기준을 통일

N_BINS = 5
MIN_PA_W = 15

rows = []
for role, g_role in pa.groupby("role"):
    try:
        g_role = g_role.copy()
        g_role["qbin"], bin_edges = pd.qcut(g_role["pitch_num_in_game"], N_BINS, labels=False, retbins=True, duplicates="drop")
    except ValueError:
        continue
    edges = [int(round(e)) for e in bin_edges]
    bin_labels = {i: f"{1 if i == 0 else edges[i] + 1}-{edges[i+1]}" for i in range(len(edges) - 1)}

    for pid, g in g_role.groupby("pitcher"):
        bucket_vals = {}
        for qb, sub in g.groupby("qbin"):
            w = sub["season_weight"].sum()
            if w >= MIN_PA_W:
                bucket_vals[qb] = (wavg(sub["estimated_woba_using_speedangle"], sub["season_weight"]), len(sub))
        if 0 not in bucket_vals:
            continue
        fresh_val = bucket_vals[0][0]
        for qb, (val, n) in bucket_vals.items():
            rows.append({
                "pitcher_id": pid, "role": role, "bucket": f"q{int(qb)}",
                "bucket_range": bin_labels.get(int(qb), "?"),
                "xwoba_allowed": round(val, 4), "pa": n,
                "delta_vs_fresh": round(val - fresh_val, 4),
            })

out = pd.DataFrame(rows)
ids = out["pitcher_id"].astype(int).unique().tolist()
lookup = pb.playerid_reverse_lookup(ids, key_type="mlbam")
lookup["name"] = lookup["name_last"].str.title() + ", " + lookup["name_first"].str.title()
out = out.merge(lookup[["key_mlbam", "name"]], left_on="pitcher_id", right_on="key_mlbam", how="left").drop(columns=["key_mlbam"])

out.to_csv("pitcher_pitchcount.csv", index=False)
print("저장됨: pitcher_pitchcount.csv", out.shape)
print("\n보직별 투수 수:")
print(out.groupby("role")["pitcher_id"].nunique())
