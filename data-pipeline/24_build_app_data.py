"""
24_build_app_data.py — data/ 의 CSV·JSON → src/data/*.json (앱이 불러오는 데이터) 생성·검증
------------------------------------------------------------
    python data-pipeline/24_build_app_data.py --verify   # CSV로 만든 값이 현재 src/data/*.json 과 같은지만 비교
    python data-pipeline/24_build_app_data.py --write    # src/data/*.json 을 CSV 기준으로 다시 생성

저장소 루트에서 실행하세요 (필요: pandas).
"""
import argparse, json, math, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "src" / "data"
FILES = {  # 상수 이름 -> src/data 파일 (src/dataStore.js 가 같은 이름으로 불러옵니다)
    "BATTERS": "batters", "PITCHERS": "pitchers", "TEAMS": "teams", "MODEL_PARAMS": "model_params",
    "BATTER_PROFILE2": "batter_profile", "PITCHER_PROFILE2": "pitcher_profile", "PITCHER_FINISHER": "pitcher_finisher",
    "PITCHER_ARSENAL": "pitcher_arsenal", "BATTER_PITCHTYPE": "batter_pitchtype", "PITCHER_ZONE": "pitcher_zone",
    "BATTER_ZONE": "batter_zone", "LEAGUE_ZONE": "league_zone", "BVP_MAP": "bvp", "PARK_DELTA": "park_delta",
    "SPRINT_SPEED": "sprint_speed", "FIELDER_DEFENSE": "fielder_defense", "CATCHER_CS": "catcher_cs",
    "BATTER_SPRAY": "batter_spray", "PITCHER_USAGE_SEASON": "pitcher_usage_season", "PITCH_LOCATIONS": "pitch_locations", "PITCH_MOVEMENT": "pitch_movement", "BATTER_SWING_LOC": "batter_swing_loc", "BATTED_BALLS": "batted_balls", "BARREL_ZONE": "barrel_zone", "LEAGUE_MOVEMENT": "league_movement", "PITCH_VALUE": "pitch_value", "SAVANT_BATTER": "savant_batter", "SAVANT_PITCHER": "savant_pitcher",
    "PITCHER_COUNT_MIX": "pitcher_count_mix", "PITCHER_PITCH_ZONE": "pitcher_pitch_zone",
    "PITCHER_PITCH_METRICS": "pitcher_pitch_metrics", "BATTER_PITCH_METRICS": "batter_pitch_metrics", "LEAGUE_PITCH_METRICS": "league_pitch_metrics",
    "UMPIRE_ZONES": "umpire_zones", "REST_EFFECTS": "rest_effects", "ROLE_PITCH_BUCKETS": "role_pitch_buckets",
}
MIN_BVP_PA = 5          # 상대전적(BVP): 타석 5 이상만
LOW_SAMPLE_PA = 15      # 좌/우 스플릿 표본 15타석 미만이면 lowSample


def rd(name):
    return pd.read_csv(DATA / name)


def isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def rnd(x, nd):
    return None if isnan(x) else round(float(x), nd)


def sid(x):
    return str(int(x))


# ====================================================================== 단순 변환
def nested(df, k1, k2, val, nd, key_cast=sid, k2_cast=str):
    out = {}
    for a, b, v in zip(df[k1], df[k2], df[val]):
        if isnan(v):
            continue
        out.setdefault(key_cast(a), {})[k2_cast(b)] = round(float(v), nd)
    return out


def opt_csv(name):
    """15~17번 스크립트 산출물(선택). 없으면 None -> 앱의 '볼카운트 추천' 카드가 '데이터 없음'으로 동작"""
    return rd(name) if (DATA / name).exists() else None


METRIC_COLS = {"n": "n", "swing": "swing_pp", "whiff": "whiff_pp", "bip": "bip_pp", "gb": "gb_pp", "air": "air_pp", "k": "k_pp", "dmg": "damage_pp"}


def metric_dict(r):
    return {k: round(float(getattr(r, c)), 4) for k, c in METRIC_COLS.items()}


def build_pitch_advice():
    o = {k: {} for k in ("PITCHER_COUNT_MIX", "PITCHER_PITCH_ZONE", "PITCHER_PITCH_METRICS",
                         "BATTER_PITCH_METRICS", "LEAGUE_PITCH_METRICS")}
    df = opt_csv("pitcher_count_mix.csv")
    if df is not None:   # {투수: {타석방향: {카운트구간: {n: 가중 투구수, mix: {구종: 비율}}}}}
        for r in df.itertuples():
            cell = o["PITCHER_COUNT_MIX"].setdefault(sid(r.pitcher), {}).setdefault(r.stand, {}).setdefault(r.bucket, {"n": 0.0, "mix": {}})
            cell["n"] = round(cell["n"] + float(r.n), 1)
            cell["mix"][r.pitch_type] = round(float(r.share), 4)
    df = opt_csv("pitcher_pitch_zone.csv")
    if df is not None:   # {투수: {구종: {존: 비율}}}
        for r in df.itertuples():
            o["PITCHER_PITCH_ZONE"].setdefault(sid(r.pitcher), {}).setdefault(r.pitch_type, {})[str(int(r.zone))] = round(float(r.pct), 4)
    for fname, key, idcol in (("pitcher_pitch_metrics.csv", "PITCHER_PITCH_METRICS", "pitcher"), ("batter_pitch_metrics.csv", "BATTER_PITCH_METRICS", "batter")):
        df = opt_csv(fname)
        if df is not None:   # {선수: {구종: 지표}}
            for r in df.itertuples():
                o[key].setdefault(sid(getattr(r, idcol)), {})[r.pitch_type] = metric_dict(r)
    df = opt_csv("league_pitch_metrics.csv")
    if df is not None:       # {카운트구간 또는 'all': {구종: 지표}}
        for r in df.itertuples():
            o["LEAGUE_PITCH_METRICS"].setdefault(r.bucket, {})[r.pitch_type] = metric_dict(r)
    return o


def build_umpires():
    """주심별 존 경향 (19·20번 스크립트 산출물, 선택). 가장 최근 시즌에 판정한 주심만 앱에 올립니다."""
    df = opt_csv("umpire_zones.csv")
    if df is None:
        return {"UMPIRE_ZONES": {}}
    if "last_game_date" in df.columns:
        df = df[df.last_game_date.astype(str).str[:4] == df.last_game_date.astype(str).str[:4].max()]
    out = {str(int(r.ump_id)): {"name": r.ump_name, "games": int(r.games), "calls": int(r.calls), "csOver": round(float(r.cs_over), 2),
                                "left": round(float(r.left), 2), "right": round(float(r.right), 2),
                                "low": round(float(r.low), 2), "high": round(float(r.high), 2)} for r in df.itertuples()}
    return {"UMPIRE_ZONES": out}


def build_bullpen():
    """불펜 가용성 (21번 스크립트 산출물, 선택): 연속 등판일수별 구원 투수 성적 영향표(참고 근거)"""
    out = {"REST_EFFECTS": {}}
    e = opt_csv("rest_effects.csv")
    if e is not None:
        for r in e.itertuples():
            out["REST_EFFECTS"].setdefault(r.dim, {})[str(r.bin)] = {
                "n": int(r.n_pa), "dx": round(float(r.delta_xwoba), 4), "se": round(float(r.se), 4),
                "dv": None if isnan(r.delta_velo) else round(float(r.delta_velo), 3)}
    return out


def build_usage_season():
    """15a번 산출물 -> {투수번호: {시즌: {"L": {"n": 투구수, "mix": {구종: 비율}}, "R": {...}}}} (비율 1% 미만 구종은 생략). 파일이 없으면 빈 데이터"""
    df = opt_csv("pitcher_usage_season.csv")
    res = {}
    if df is not None:
        tot = df.groupby(["pitcher", "season", "stand"])["n"].transform("sum")
        df = df.assign(share=df["n"] / tot, tot=tot)
        for pid, season, stand, pt, share, t in zip(df.pitcher, df.season, df.stand, df.pitch_type, df.share, df.tot):
            side = res.setdefault(sid(pid), {}).setdefault(str(int(season)), {}).setdefault(stand, {"n": int(t), "mix": {}})
            if share >= 0.01:
                side["mix"][str(pt)] = round(float(share), 3)
    return {"PITCHER_USAGE_SEASON": res}


def build_locations():
    """15b번 산출물 -> {투수번호: {시즌: {구종: {"n": 전체 투구 수, "p": [x, z, x, z, …] (0.1피트 정수)}}}}. 파일이 없으면 빈 데이터"""
    df = opt_csv("pitch_locations.csv")
    res = {}
    if df is not None:
        for pid, season, pt, n, pts in zip(df.pitcher, df.season, df.pitch_type, df.n, df.pts):
            flat = [int(v) for pair in str(pts).split(";") for v in pair.split()]
            res.setdefault(sid(pid), {}).setdefault(str(int(season)), {})[str(pt)] = {"n": int(n), "p": flat}
    return {"PITCH_LOCATIONS": res}


def build_swing_locations():
    """15d번 산출물 -> {타자번호: {시즌: {"nc": 시즌 전체 타격(맞힌 공) 수, "nw": 시즌 전체 헛스윙 수, "c": [x, z, …] 타격 위치, "w": [x, z, …] 헛스윙 위치 (0.1피트 정수)}}}. 파일이 없으면 빈 데이터"""
    df = opt_csv("swing_locations.csv")
    res = {}
    if df is not None and "contact_pts" in df.columns:   # 예전(스윙 전체) 형식의 CSV 는 무시 → 15d 를 다시 실행해야 함
        flat = lambda v: [] if not isinstance(v, str) else [int(t) for pair in v.split(";") for t in pair.split()]
        for r in df.to_dict("records"):
            res.setdefault(sid(r["batter"]), {})[str(int(r["season"]))] = {
                "nc": int(r["n_contact"]), "nw": int(r["n_whiff"]), "c": flat(r["contact_pts"]), "w": flat(r["whiff_pts"])}
    return {"BATTER_SWING_LOC": res}


def build_batted_balls():
    """15e번 산출물 -> BATTED_BALLS {타자번호: {시즌: {"n": 시즌 전체 타구 수, "p": [속도×10, 발사각×10, 배럴(0/1), …]}}}, BARREL_ZONE {정수 mph: [최소 발사각, 최대 발사각]}. 파일이 없으면 빈 데이터"""
    bb, zone = {}, {}
    df = opt_csv("batted_balls.csv")
    if df is not None:
        for r in df.to_dict("records"):
            flat = [int(t) for trip in str(r["pts"]).split(";") for t in trip.split()]
            bb.setdefault(sid(r["batter"]), {})[str(int(r["season"]))] = {"n": int(r["n"]), "p": flat}
    df = opt_csv("barrel_zone.csv")
    if df is not None:
        for r in df.to_dict("records"):
            zone[str(int(r["mph"]))] = [round(float(r["la_min"]), 1), round(float(r["la_max"]), 1)]
    return {"BATTED_BALLS": bb, "BARREL_ZONE": zone}


def build_pitch_value():
    """23b번 산출물 -> PITCH_VALUE {투수번호: {시즌: {구종: [투구 수, RV/100]}}} (Savant 값 그대로, 클수록 투수에게 좋음). 파일이 없으면 빈 데이터"""
    pv = {}
    df = opt_csv("pitch_value.csv")
    if df is not None:
        for r in df.to_dict("records"):
            if isnan(r["rv100"]):
                continue
            pv.setdefault(sid(r["player_id"]), {}).setdefault(str(int(r["year"])), {})[str(r["pitch_type"])] = [int(r["pitches"]), round(float(r["rv100"]), 1)]
    return {"PITCH_VALUE": pv}


def build_movement():
    """15c번 산출물 -> PITCH_MOVEMENT {투수번호: {시즌: {"h": 투구 손, "a": 팔 각도(없으면 None), "N": 시즌 전체 투구 수, "t": {구종: {"n", "v": 평균 구속, "m": [x, z, …] 0.5인치 정수}}}}},
    LEAGUE_MOVEMENT {시즌: {투구 손: {구종: {"n", "x", "z", "v"}}}} (인치, 투수 시점 오른쪽(3루 쪽)이 +x). 파일이 없으면 빈 데이터"""
    pm, lm = {}, {}
    df = opt_csv("pitch_movement.csv")
    if df is not None:
        for r in df.to_dict("records"):
            e = pm.setdefault(sid(r["pitcher"]), {}).setdefault(str(int(r["season"])), {
                "h": r["hand"], "a": None if isnan(r["arm_angle"]) else round(float(r["arm_angle"])), "N": int(r["total"]), "t": {}})
            flat = [int(v) for pair in str(r["pts"]).split(";") for v in pair.split()]
            e["t"][str(r["pitch_type"])] = {"n": int(r["n"]), "v": None if isnan(r["mph"]) else round(float(r["mph"]), 1), "m": flat}
    df = opt_csv("league_movement.csv")
    if df is not None:
        for r in df.to_dict("records"):
            lm.setdefault(str(int(r["season"])), {}).setdefault(r["hand"], {})[str(r["pitch_type"])] = {
                "n": int(r["n"]), "x": round(float(r["x"]), 2), "z": round(float(r["z"]), 2), "v": round(float(r["mph"]), 1)}
    return {"PITCH_MOVEMENT": pm, "LEAGUE_MOVEMENT": lm}


def build_savant():
    """23a_savant_percentiles.py 산출물 -> {선수번호: {연도: {"p": {지표: 퍼센타일}, "v": {지표: 수치}}}}. 파일이 없으면 빈 데이터(앱은 '퍼센타일 데이터 없음'으로 안내)"""
    out = {}
    for kind, key in (("batter", "SAVANT_BATTER"), ("pitcher", "SAVANT_PITCHER")):
        res = {}
        for tag, fld in (("pct", "p"), ("val", "v")):
            df = opt_csv(f"savant_{tag}_{kind}.csv")
            if df is None or "player_id" not in df.columns or "year" not in df.columns:
                continue
            for rec in df.to_dict("records"):
                d = {}
                for k, v in rec.items():
                    if k in ("player_id", "year") or isnan(v) or isinstance(v, str):
                        continue
                    d[k] = int(round(v)) if fld == "p" else round(float(v), 3)
                if d:
                    res.setdefault(sid(rec["player_id"]), {}).setdefault(str(int(rec["year"])), {})[fld] = d
        out[key] = res
    return out


def build_simple():
    o = {}
    o["TEAMS"] = sorted(rd("park_factors.csv").team)
    # 구장 효과(실제 wOBA − xwOBA 의 구장별 평균, 표본 수축): 22_park_effect.py 산출물. 없으면 빈 값 → 앱은 구장 보정 0
    o["PARK_DELTA"] = ({t: round(float(d), 5) for t, d in zip(*[rd("park_delta.csv")[c] for c in ("team", "delta")])}
                       if (DATA / "park_delta.csv").exists() else {})
    sp = rd("sprint_speed.csv")
    o["SPRINT_SPEED"] = {sid(a): round(float(b), 1) for a, b in zip(sp.mlbam_id, sp.sprint_speed)}
    o["PITCHER_ARSENAL"] = nested(rd("pitcher_arsenal.csv"), "pitcher", "pitch_type", "pct", 4, k2_cast=str)
    o["PITCHER_ZONE"] = nested(rd("pitcher_zone.csv"), "pitcher", "zone", "pct", 4, k2_cast=sid)
    o["BATTER_PITCHTYPE"] = nested(rd("batter_pitchtype.csv"), "batter", "pitch_type", "xwoba", 4, k2_cast=str)
    o["BATTER_ZONE"] = nested(rd("batter_zone.csv"), "batter", "zone", "xwoba", 4, k2_cast=sid)
    # 존별 리그 평균 타구 질 (16번 league_zone.csv, 타구 수 가중). 없으면 타자별 존 값의 단순 평균으로 대신
    if (DATA / "league_zone.csv").exists():
        lz = rd("league_zone.csv")
        o["LEAGUE_ZONE"] = {sid(z): round(float(v), 4) for z, v in zip(lz.zone, lz.xwoba)}
    else:
        bz = rd("batter_zone.csv").dropna(subset=["xwoba"])
        o["LEAGUE_ZONE"] = {sid(z): round(float(v), 4) for z, v in bz.groupby("zone")["xwoba"].mean().items()}
    # 타자별 타구 방향 비율 (14_batter_spray.py). CSV가 아직 없으면 빈 데이터 -> 앱은 균등 가중으로 동작
    o["BATTER_SPRAY"] = nested(rd("batter_spray.csv"), "batter", "position", "share", 4, k2_cast=str) if (DATA / "batter_spray.csv").exists() else {}
    o.update(build_pitch_advice())
    o.update(build_savant())
    o.update(build_usage_season())
    o.update(build_locations())
    o.update(build_movement())
    o.update(build_pitch_value())
    o.update(build_swing_locations())
    o.update(build_batted_balls())
    o.update(build_umpires())
    o.update(build_bullpen())
    o["FIELDER_DEFENSE"] = nested(rd("fielder_defense.csv"), "mlbam_id", "position", "factor", 4, k2_cast=str)
    fi = rd("pitcher_finisher.csv")
    o["PITCHER_FINISHER"] = {sid(p): {"pt": t, "share": round(float(x), 4)}
                             for p, t, x in zip(fi.pitcher, fi.finisher_pitch, fi.two_strike_share)}
    bv = rd("bvp_records.csv")
    bv = bv[bv.pa >= MIN_BVP_PA]
    o["BVP_MAP"] = {f"{int(b)}:{int(p)}": [round(float(x), 4), int(n)] for b, p, x, n in zip(bv.batter, bv.pitcher, bv.xwoba, bv.pa)}
    o["MODEL_PARAMS"] = json.load(open(DATA / "model_params3.json", encoding="utf-8"))
    # 투구수 구간 경계: 보직별 bucket_range "lo-hi"
    pc = rd("pitcher_pitchcount.csv")
    rb = {}
    for role, g in pc.groupby("role"):
        rows = g.drop_duplicates("bucket").sort_values("bucket")
        rb[role] = [{"bucket": b, "lo": int(rg.split("-")[0]), "hi": int(rg.split("-")[1])} for b, rg in zip(rows.bucket, rows.bucket_range)]
    o["ROLE_PITCH_BUCKETS"] = rb
    return o


# ====================================================================== 포수
def build_catcher():
    c = rd("catcher_cs.csv")   # 07_catcher_throwing.py 산출물 (4시즌 가중)
    out = {sid(r.mlbam_id): {"csPct": round(float(r.cs_pct), 4), "popTime": None if isnan(r.pop_time) else round(float(r.pop_time), 3),
                             "attempts": int(r.attempts), "name": r.name, "team": r.team} for r in c.itertuples()}
    league = (c.cs_pct * c.attempts).sum() / c.attempts.sum()
    return {"CATCHER_CS": {"catchers": out, "leagueAvgCs": round(float(league), 4)}}


# ====================================================================== 프로필 / 선수 목록
def build_players(simple):
    bprof = rd("batter_profiles2.csv")
    pprof = rd("pitcher_profiles2.csv")
    ph = rd("batter_pinchhit.csv"); slot = rd("batter_lineup_slot.csv"); ro = rd("pitcher_roles.csv")
    pc = rd("pitcher_pitchcount.csv"); teams = rd("player_teams.csv")
    team_of = {int(a): t for a, t in zip(teams.mlbam_id, teams.team)}
    # 은퇴 선수 제외: player_status.csv(18_player_status.py, MLB Stats API의 active 플래그)에서 active=False인 선수
    retired = set()
    if (DATA / "player_status.csv").exists():
        st = rd("player_status.csv")
        retired = {int(a) for a, ok in zip(st.mlbam_id, st.active) if str(ok).lower() in ("false", "0")}
    else:
        print("[안내] player_status.csv 없음 → 은퇴 선수 필터 생략 (python 18_player_status.py 실행 필요)")
    ix = lambda df, col: df.set_index(df[col].astype(int))

    ph_i, slot_i = ix(ph, "batter_id"), ix(slot, "batter_id")
    BP = {}
    for r in bprof.itertuples():
        i = int(r.mlbam_id)
        d = {"ev": rnd(r.b_ev, 4), "xwobaOverall": rnd(r.b_xwoba_overall, 4)}
        if i in slot_i.index and slot_i.at[i, "total_starts"] >= 20:
            d["lineupSlot"] = int(slot_i.at[i, "most_common_slot"])
        if i in ph_i.index and not isnan(ph_i.at[i, "xwoba_pinchhit"]) and not isnan(ph_i.at[i, "xwoba_overall"]):
            d["pinchHitDelta"] = rnd(ph_i.at[i, "xwoba_pinchhit"] - ph_i.at[i, "xwoba_overall"], 4)
        BP[sid(i)] = d

    ro_i = ix(ro, "mlbam_id")
    pcd = {}
    for pid, g in pc.groupby("pitcher_id"):
        pcd[int(pid)] = {b: rnd(v, 4) for b, v in zip(g.bucket, g.delta_vs_fresh)}
    PP = {}
    for r in pprof.itertuples():
        i = int(r.mlbam_id)
        d = {"velo": rnd(r.p_velo, 4), "ext": rnd(r.p_ext, 4), "armangle": rnd(r.p_armangle, 4),
             "evallowed": rnd(r.p_evallowed, 4), "hardhitallowed": rnd(r.p_hardhitallowed, 4)}
        d["role"] = ro_i.at[i, "role"] if i in ro_i.index else "중간계투"
        if i in pcd:
            d["pitchCountDelta"] = pcd[i]
        PP[sid(i)] = d

    # ---- BATTERS / PITCHERS 목록 (프로필이 있는 선수만, id 오름차순)
    bs = rd("batter_splits_vs_hand_fixed.csv"); ps = rd("pitcher_splits_vs_hand.csv")
    bname = {int(a): n for a, n in zip(bprof.mlbam_id, bprof.name)}
    bpa = {int(a): int(n) for a, n in zip(bprof.mlbam_id, bprof.pa)}
    BATTERS = []
    for pid, g in bs.groupby("batter"):
        pid = int(pid)
        if sid(pid) not in BP or pid in retired:
            continue
        # 스위치 판정: 양 타석 모두 있고 소수 쪽이 5% 이상일 때만 (1타석짜리 반대편 기록 때문에 일반 타자가 S로 분류되던 문제)
        st_pa = g.groupby("stand").pa_events.sum()
        bats = "S" if (len(st_pa) > 1 and st_pa.min() / st_pa.sum() >= 0.05) else st_pa.idxmax()
        sp = {}
        for vs, gg in g.groupby("vs_pitcher_hand"):
            r = gg.sort_values("pa_events", kind="stable").iloc[-1]  # 스위치히터: 같은 상대 손 행이 둘이면(양 타석) 표본이 많은 쪽. 예전엔 파일상 마지막 행이라 거의 안 서는 타석(1~40타석)이 뽑히는 버그가 있었음
            sp[vs] = {"xwoba": rnd(r.xwoba, 3), "pa": int(r.pa_events), "lowSample": bool(r.pa_events < LOW_SAMPLE_PA)}
        BATTERS.append({"id": f"b{pid}", "name": bname[pid], "bats": bats, "pa": bpa[pid], "splits": sp, "team": team_of.get(pid)})
    BATTERS.sort(key=lambda x: int(x["id"][1:]))

    pname = {int(a): n for a, n in zip(pprof.mlbam_id, pprof.name)}
    ppa = {int(a): int(n) for a, n in zip(pprof.mlbam_id, pprof.pa)}
    PITCHERS = []
    for pid, g in ps.groupby("pitcher"):
        pid = int(pid)
        if sid(pid) not in PP or pid in retired:
            continue
        sp = {}
        for vs, gg in g.groupby("vs_batter_stand"):
            r = gg.sort_values("pa_events", ascending=False).iloc[0]
            sp[vs] = {"xwoba": rnd(r.xwoba_allowed, 3), "pa": int(r.pa_events), "lowSample": bool(r.pa_events < LOW_SAMPLE_PA)}
        PITCHERS.append({"id": f"p{pid}", "name": pname[pid], "throws": g.p_throws.iloc[0], "pa": ppa[pid], "splits": sp,
                         "team": team_of.get(pid)})
    PITCHERS.sort(key=lambda x: int(x["id"][1:]))
    return {"BATTER_PROFILE2": BP, "PITCHER_PROFILE2": PP, "BATTERS": BATTERS, "PITCHERS": PITCHERS}


def build_all():
    out = build_simple()
    out.update(build_catcher())
    out.update(build_players(out))
    return out


# ====================================================================== JSON 입출력
def read_embedded(name):
    p = OUT / (FILES[name] + ".json")
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def close(a, b, tol=1e-9, path="", diffs=None):
    diffs = [] if diffs is None else diffs
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a: diffs.append(f"{path}/{k}: 앱에만 있음")
            elif k not in b: diffs.append(f"{path}/{k}: CSV에만 있음")
            else: close(a[k], b[k], tol, f"{path}/{k}", diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): diffs.append(f"{path}: 길이 {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)): close(x, y, tol, f"{path}[{i}]", diffs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > tol: diffs.append(f"{path}: {a} vs {b}")
    elif a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")
    return diffs


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify", action="store_true", help="파일은 수정하지 않고 비교만")
    g.add_argument("--write", action="store_true", help="src/data/*.json 을 다시 생성")
    args = ap.parse_args()

    built = build_all()
    n_bad = 0
    for name, val in built.items():
        cur = read_embedded(name)
        diffs = close(val, cur) if cur is not None else ["파일 없음"]
        if diffs:
            n_bad += 1
            print(f"[다름] {name}: {len(diffs)}건  예) {diffs[:3]}")
        else:
            print(f"[일치] {name}")
    if args.write:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, val in built.items():
            (OUT / (FILES[name] + ".json")).write_text(json.dumps(val, ensure_ascii=False), encoding="utf-8")
        print(f"src/data/*.json {len(built)}개 생성 완료")
    else:
        print(f"\n비교 결과: {len(built) - n_bad}/{len(built)}개 일치")
        sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
