"""
투구 단위 분석 스크립트들이 같이 쓰는 공용 함수.
카운트 구간(add_pitch_flags 의 bucket)은 앱(src/pitchAdvice.js 의 countBucket)과 같아야 합니다.
"""
import numpy as np
import pandas as pd

BUCKETS = ["start", "ahead", "even", "behind", "three_ball", "two_strike", "full"]

SWING_DESC = {"swinging_strike", "swinging_strike_blocked", "foul", "foul_tip", "foul_bunt", "missed_bunt",
              "hit_into_play", "bunt_foul_tip"}
WHIFF_DESC = {"swinging_strike", "swinging_strike_blocked", "foul_tip", "missed_bunt"}
STRIKEOUT_EVENTS = {"strikeout", "strikeout_double_play"}
AIR_TYPES = {"fly_ball", "line_drive", "popup"}


def add_pitch_flags(df):
    """카운트 구간·스윙·헛스윙·인플레이·땅볼/뜬공·삼진 플래그를 붙인 복사본을 반환."""
    d = df.dropna(subset=["pitch_type", "balls", "strikes"]).copy()
    d = d[(d["balls"] <= 3) & (d["strikes"] <= 2)]
    b = d["balls"].astype(int).to_numpy()
    s = d["strikes"].astype(int).to_numpy()
    bucket = np.select(
        [(b == 0) & (s == 0), (b == 3) & (s == 2), s == 2, b == 3, s > b, s == b],
        ["start", "full", "two_strike", "three_ball", "ahead", "even"], default="behind")
    d["bucket"] = bucket
    desc = d["description"]
    d["swing"] = desc.isin(SWING_DESC).astype(float)
    d["whiff"] = desc.isin(WHIFF_DESC).astype(float)
    d["bip"] = (desc == "hit_into_play").astype(float)
    bbt = d["bb_type"] if "bb_type" in d.columns else pd.Series(index=d.index, dtype=object)
    d["gb"] = ((d["bip"] == 1) & (bbt == "ground_ball")).astype(float)
    d["air"] = ((d["bip"] == 1) & bbt.isin(AIR_TYPES)).astype(float)
    d["k_end"] = d["events"].isin(STRIKEOUT_EVENTS).astype(float)
    # 인플레이 타구의 기대 wOBA (없으면 0) — '투구당 기대 피해(damage_pp)'의 재료
    d["xw_bip"] = np.where(d["bip"] == 1, d["estimated_woba_using_speedangle"].fillna(0.0), 0.0)
    d["w"] = d["season_weight"] if "season_weight" in d.columns else 1.0
    return d


def weighted_rates(g_df, by):
    """by 컬럼들로 묶어 투구당 지표를 가중 평균으로 계산. n 은 가중 투구수."""
    cols = ["swing", "whiff", "bip", "gb", "air", "k_end", "xw_bip"]
    tmp = g_df.copy()
    for c in cols:
        tmp[c] = tmp[c] * tmp["w"]
    agg = tmp.groupby(by).agg(n=("w", "sum"), **{c: (c, "sum") for c in cols}).reset_index()
    out = agg[by + ["n"]].copy()
    out["swing_pp"] = agg["swing"] / agg["n"]
    out["whiff_pp"] = agg["whiff"] / agg["n"]
    out["bip_pp"] = agg["bip"] / agg["n"]
    out["gb_pp"] = agg["gb"] / agg["n"]
    out["air_pp"] = agg["air"] / agg["n"]
    out["k_pp"] = agg["k_end"] / agg["n"]
    out["damage_pp"] = agg["xw_bip"] / agg["n"]          # 투구 1개당 인플레이 기대 wOBA 합 (타구 질 × 인플레이 확률)
    out["n"] = out["n"].round(1)
    return out
