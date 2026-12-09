"""
Savant 퍼센타일 순위와 대표 수치 — 앱의 "선수 서번트" 탭용
------------------------------------------------------------
Baseball Savant 의 선수 카드 막대(0~100 퍼센타일)와, 그 옆 숫자(xwOBA·타구속도 등) 중 받을 수 있는 것을 시즌별로 내려받는다.
  · 퍼센타일: Savant "percentile-rankings" CSV (타자 type=batter / 투수 type=pitcher). 열 이름은 Savant 가 주는 그대로 저장하고 앱이 아는 열만 쓴다.
  · 수치: Savant 리더보드 여러 개에서 지표마다 후보 열 이름을 찾아 채운다.
      expected_statistics(xwOBA·xBA·xSLG·xERA) · statcast(타구속도·배럴·강한 타구) · custom(삼진·볼넷·헛스윙·유인구 추격 %) ·
      bat-tracking(배트 속도·정타 %) · outs_above_average(수비 범위) · arm-strength(송구 강도) · sprint_speed · pitch-arsenals(패스트볼 구속)
    받지 못하거나 열 이름이 다르면 그 칸만 비고(앱은 퍼센타일만 표시), 못 채운 지표와 그 리더보드의 실제 열 이름을 화면에 출력한다.
시즌은 season_weighting.SEASON_WEIGHTS 의 연도. 인터넷이 필요하다 (07번과 같은 방식: requests).

    python 23a_savant_percentiles.py

산출물 (data/ 에도 복사됨)
    savant_pct_batter.csv, savant_pct_pitcher.csv  : player_id, year, <퍼센타일 열…>
    savant_val_batter.csv, savant_val_pitcher.csv  : player_id, year, xwoba, xba, xslg, xera(투수), exit_velocity, brl_percent, hard_hit_percent
"""
import io
import sys

import pandas as pd
import requests
import season_weighting  # noqa: F401  (to_csv 결과를 data/ 에도 복사)
from season_weighting import SEASON_WEIGHTS

HEAD = {"User-Agent": "Mozilla/5.0"}
BASE = "https://baseballsavant.mlb.com"


def get_csv(url):
    r = requests.get(url, timeout=60, headers=HEAD)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content))
    df.columns = [str(c).strip().lower().lstrip("﻿") for c in df.columns]
    return df


def with_id(df):
    """선수 번호 열 이름이 파일마다 다름"""
    for c in ("player_id", "mlbam_id", "entity_id", "fielder_id", "id", "batter", "pitcher"):
        if c in df.columns:
            return df.rename(columns={c: "player_id"}) if c != "player_id" else df
    raise KeyError("선수 번호 열을 찾지 못함: " + ", ".join(df.columns[:8]))


SOURCES = {  # 리더보드 이름 -> (대상, URL 만드는 함수)
    "exp": ("both", lambda k, y: f"{BASE}/leaderboard/expected_statistics?type={k}&year={y}&position=&team=&min=1&csv=true"),
    "ev": ("both", lambda k, y: f"{BASE}/leaderboard/statcast?type={k}&year={y}&abs=1&player_type={k}&csv=true"),
    "custom": ("both", lambda k, y: f"{BASE}/leaderboard/custom?year={y}&type={k}&filter=&min=1&selections=k_percent,bb_percent,whiff_percent,oz_swing_percent&chart=false&x=k_percent&y=k_percent&r=no&chartType=beeswarm&sort=k_percent&sortDir=desc&csv=true"),
    "bat": ("batter", lambda k, y: f"{BASE}/leaderboard/bat-tracking?attackZone=&batSide=&contactType=&count=&dateStart={y}-01-01&dateEnd={y}-12-31&gameType=R&isHardHit=&minSwings=1&minGroupSwings=1&pitchHand=&pitchType=&team=&type=batter&seasonStart={y}&seasonEnd={y}&csv=true"),
    "oaa": ("batter", lambda k, y: f"{BASE}/leaderboard/outs_above_average?type=Fielder&startYear={y}&endYear={y}&split=no&team=&range=year&min=1&pos=&roles=&viz=hide&csv=true"),
    "arm": ("batter", lambda k, y: f"{BASE}/leaderboard/arm-strength?type=player&year={y}&minThrows=1&pos=&team=&csv=true"),
    "sprint": ("batter", lambda k, y: f"{BASE}/leaderboard/sprint_speed?min_season={y}&max_season={y}&position=&team=&min=1&csv=true"),
    "arsenal": ("pitcher", lambda k, y: f"{BASE}/leaderboard/pitch-arsenals?year={y}&min=1&type=avg_speed&hand=&csv=true"),
    "arsenal_n": ("pitcher", lambda k, y: f"{BASE}/leaderboard/pitch-arsenals?year={y}&min=1&type=n_&hand=&csv=true"),   # 구종 비율(구속 가중치용)
}
# 앱 수치 이름 -> (리더보드, 후보 열 이름들, 대상, 퍼센트 값 여부: 1 이하 비율로 오면 ×100)
VALUES = {   # 앱 수치 이름 -> ([(리더보드, 후보 열…)…] 여러 후보 중 퍼센타일과 순위가 가장 잘 맞는 것을 고름, 대상, 퍼센트 값 여부)
    "xwoba": ([("exp", ["est_woba", "xwoba"])], "both", False), "xba": ([("exp", ["est_ba", "xba"])], "both", False),
    "xslg": ([("exp", ["est_slg", "xslg"])], "both", False), "xera": ([("exp", ["xera"])], "pitcher", False),
    "exit_velocity": ([("ev", ["avg_hit_speed", "avg_ev"])], "both", False),
    "brl_percent": ([("ev", ["brl_percent", "barrels_per_bbe_percent", "barrel_batted_rate"])], "both", True),
    "hard_hit_percent": ([("ev", ["ev95percent", "hard_hit_percent"])], "both", True),
    "k_percent": ([("custom", ["k_percent"])], "both", True), "bb_percent": ([("custom", ["bb_percent"])], "both", True),
    "whiff_percent": ([("custom", ["whiff_percent"])], "both", True), "chase_percent": ([("custom", ["oz_swing_percent", "chase_percent"])], "both", True),
    "bat_speed": ([("bat", ["avg_bat_speed", "avg_swing_speed", "bat_speed"])], "batter", False),
    "squared_up_rate": ([("bat", ["squared_up_per_swing", "squared_up_swing", "squared_up_rate"])], "batter", True),
    "oaa": ([("oaa", ["outs_above_average", "oaa"])], "batter", False),
    "arm_strength": ([("arm", ["arm_overall", "max_arm_strength", "arm_strength"])], "batter", False),
    "sprint_speed": ([("sprint", ["sprint_speed"])], "batter", False),
    # 패스트볼 구속 = 포심·싱커 구속의 구종 비율 가중 평균 (포심만/커터 포함 후보와 비교해 퍼센타일과 순위상관 0.9999 로 가장 잘 맞음)
    "fb_velocity": ([("fb_ffsi", ["v"])], "pitcher", False),
}
logged = set()

for kind in ("batter", "pitcher"):
    pct_rows, val_rows = [], []
    for year in SEASON_WEIGHTS:
        print(f"{year} {kind} 퍼센타일…")
        try:
            p = with_id(get_csv(f"{BASE}/leaderboard/percentile-rankings?type={kind}&year={year}&position=&team=&csv=true"))
            p["year"] = int(year)
            pct_rows.append(p.drop(columns=[c for c in ("player_name", "team", "name") if c in p.columns]))
            print(f"  {len(p)}명")
            if (kind, "cols") not in logged:
                logged.add((kind, "cols"))
                print(f"  [열] {kind} 퍼센타일 파일 열: {', '.join(p.columns)}")
        except Exception as e:
            print(f"  실패: {e}", file=sys.stderr)
        tables = {}
        for key, (who, url) in SOURCES.items():
            if who not in ("both", kind):
                continue
            try:
                tables[key] = with_id(get_csv(url(kind, year))).drop_duplicates("player_id").set_index("player_id")
            except Exception as e:
                print(f"  {key} 수치 실패(건너뜀): {e}", file=sys.stderr)
        if kind == "pitcher" and "arsenal" in tables and "arsenal_n" in tables:   # 포심+싱커(+커터) 구속을 구종 비율로 가중 평균
            sp, nn = tables["arsenal"], tables["arsenal_n"]
            for tag, types in (("fb_ffsi", ("ff", "si")),):
                num, den = None, None
                for t in types:
                    sc = next((c for c in (f"{t}_avg_speed",) if c in sp.columns), None)
                    nc = next((c for c in (f"n_{t}", f"{t}_n", f"n_{t}_pct", f"{t}_usage") if c in nn.columns), None)
                    if sc is None or nc is None:
                        print(f"  ! {tag}: {t} 열을 찾지 못함 — 구속 열: {', '.join(sp.columns[:30])} / 비율 열: {', '.join(nn.columns[:30])}", file=sys.stderr)
                        continue
                    v = pd.concat([pd.to_numeric(sp[sc], errors="coerce"), pd.to_numeric(nn[nc], errors="coerce")], axis=1, join="inner")
                    w = v.iloc[:, 1].fillna(0)
                    sv = v.iloc[:, 0].fillna(0) * w
                    num = sv if num is None else num.add(sv, fill_value=0)
                    den = w if den is None else den.add(w, fill_value=0)
                if num is not None:
                    ser = (num / den.where(den > 0)).dropna()
                    tables[tag] = pd.DataFrame({"v": ser})
        per_player = {}
        missing = []
        pct_df = pct_rows[-1] if pct_rows and int(pct_rows[-1]["year"].iloc[0]) == int(year) else None
        pct_idx = pct_df.drop_duplicates("player_id").set_index("player_id") if pct_df is not None else None

        def rho_with_pct(name, ser):
            """퍼센타일 열과 수치의 순위상관(절댓값) — 수치가 Savant 카드와 같은 정의인지 확인용"""
            if pct_idx is None or name not in pct_idx.columns:
                return None
            j = pd.concat([pd.to_numeric(pct_idx[name], errors="coerce"), ser], axis=1, join="inner").dropna()
            if len(j) < 30:
                return None
            r = j.iloc[:, 0].rank().corr(j.iloc[:, 1].rank())
            return abs(float(r)) if pd.notna(r) else None

        for name, (alts, who, as_pct) in VALUES.items():
            if who not in ("both", kind):
                continue
            best = None
            for key, cands in alts:
                t = tables.get(key)
                avail = [c for c in cands if t is not None and c in t.columns]
                if name == "squared_up_rate" and t is not None:   # 정타 %는 정의가 여러 개(스윙당/컨택트당)라 퍼센타일과 가장 잘 맞는 열을 고른다
                    avail = avail + [c for c in t.columns if "squared_up" in c and c not in avail]
                for col in avail:
                    ser = pd.to_numeric(t[col], errors="coerce").dropna()
                    if as_pct and len(ser) and ser.abs().max() <= 1.0:
                        ser = ser * 100
                    r = rho_with_pct(name, ser)
                    if best is None or (r is not None and (best[2] is None or r > best[2] + 1e-4)):
                        best = (f"{key}.{col}", ser, r)
            if best is None:
                missing.append((name, alts[0][0], tables.get(alts[0][0])))
                continue
            col, ser, r = best
            if (kind, year, name) not in logged and year == list(SEASON_WEIGHTS)[-2]:
                logged.add((kind, year, name))
                flag = "" if r is None or r >= 0.995 else "  <-- 퍼센타일과 순위가 잘 안 맞음(정의가 다를 수 있음)"
                print(f"  [확인] {kind} {name}: 열 '{col}' ↔ 퍼센타일 순위상관 {('%.4f' % r) if r is not None else '-'}{flag}")
            for pid, v in ser.items():
                per_player.setdefault(int(pid), {})[name] = float(v)
        for name, key, t in missing:
            tag = (kind, key)
            if tag in logged:
                continue
            logged.add(tag)
            cols = ", ".join(t.columns[:40]) if t is not None else "(받지 못함)"
            print(f"  ! {kind} '{name}' 를 채우지 못함 — {key} 리더보드 열: {cols}", file=sys.stderr)
        for pid, d in per_player.items():
            val_rows.append({"player_id": pid, "year": int(year), **d})
    if pct_rows:
        out = pd.concat(pct_rows, ignore_index=True)
        out.to_csv(f"savant_pct_{kind}.csv", index=False)
        print(f"저장됨: savant_pct_{kind}.csv", out.shape)
    if val_rows:
        out = pd.DataFrame(val_rows)
        out.to_csv(f"savant_val_{kind}.csv", index=False)
        print(f"저장됨: savant_val_{kind}.csv", out.shape)
