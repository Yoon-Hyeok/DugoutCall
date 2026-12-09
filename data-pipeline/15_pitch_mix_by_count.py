"""
투수의 카운트별 구종 분포 + 구종별 던지는 위치
------------------------------------------------------------
산출물
  pitcher_count_mix.csv   : pitcher, stand(L/R), bucket, pitch_type, n, share
                            (그 투수가 그 방향 타자에게 그 카운트 구간에서 던진 구종 비율, 시즌 가중치 반영)
  pitcher_pitch_zone.csv  : pitcher, pitch_type, zone, pct   (구종별로 공이 지나간 존 분포, 카운트 무관)

주의: Statcast에는 포수가 요구한 목표 위치가 없고 실제로 공이 지난 위치만 있습니다.
따라서 '코스'는 의도가 아니라 이 투수가 그 구종을 평소 어디로 던지는지의 경향입니다.

    python 15_pitch_mix_by_count.py
"""
from season_weighting import load_combined_statcast
from pitch_utils import add_pitch_flags

MIN_MIX_N = 30       # 투수×방향×구간 가중 투구수가 이보다 작으면 제외(앱이 투수 전체 비율로 대체)
MIN_ZONE_N = 25      # 투수×구종 가중 투구수가 이보다 작으면 존 분포 제외

df = load_combined_statcast()
if "game_type" in df.columns:
    df = df[df["game_type"] == "R"].copy()
d = add_pitch_flags(df)
d = d[d["stand"].isin(["L", "R"])]

g = d.groupby(["pitcher", "stand", "bucket", "pitch_type"])["w"].sum().reset_index(name="n")
tot = g.groupby(["pitcher", "stand", "bucket"])["n"].transform("sum")
g["share"] = (g["n"] / tot).round(4)
g = g[tot >= MIN_MIX_N]
g["n"] = g["n"].round(1)
g.to_csv("pitcher_count_mix.csv", index=False)
print("저장됨: pitcher_count_mix.csv", g.shape)

z = d.dropna(subset=["zone"]).copy()
z["zone"] = z["zone"].astype(int)
zg = z.groupby(["pitcher", "pitch_type", "zone"])["w"].sum().reset_index(name="n")
ztot = zg.groupby(["pitcher", "pitch_type"])["n"].transform("sum")
zg["pct"] = (zg["n"] / ztot).round(4)
zg = zg[ztot >= MIN_ZONE_N][["pitcher", "pitch_type", "zone", "pct"]]
zg.to_csv("pitcher_pitch_zone.csv", index=False)
print("저장됨: pitcher_pitch_zone.csv", zg.shape)
