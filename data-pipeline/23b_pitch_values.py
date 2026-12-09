"""
구종별 가치(런 밸류) — Baseball Savant "Pitch Arsenal Stats" 리더보드를 그대로 내려받음
------------------------------------------------------------
Savant 가 계산한 투수·구종별 RV/100(투구 100개당 런 가치)과 런 밸류, 투구 수를 시즌별로 받아 한 파일로 저장한다.
우리가 직접 계산하지 않으므로 공식 수치와 같다. 인터넷이 필요하다 (23a 와 같은 방식: requests).

    python 23b_pitch_values.py

산출물 (data/ 에도 복사됨)
    pitch_value.csv : player_id, year, pitch_type, pitches, rv100, rv, usage, whiff, woba
      rv100 / rv 는 Savant 가 주는 부호 그대로다. 어느 쪽이 투수에게 좋은 값인지는 실행 때 출력되는 상·하위 투수로 확인한다.
열 이름이 다르면 받은 열 목록을 출력하고 그 칸만 비운다. 시즌은 season_weighting.SEASON_WEIGHTS 의 연도.
"""
import io
import sys

import pandas as pd
import requests
import season_weighting  # noqa: F401  (to_csv 결과를 data/ 에도 복사)
from season_weighting import SEASON_WEIGHTS

HEAD = {"User-Agent": "Mozilla/5.0"}
BASE = "https://baseballsavant.mlb.com"
URL = BASE + "/leaderboard/pitch-arsenal-stats?type=pitcher&pitchType=&year={y}&team=&min=1&csv=true"
# 앱에서 쓰는 이름 -> Savant 열 이름 후보
COLS = {
    "pitch_type": ["pitch_type"], "pitches": ["pitches", "n"], "rv100": ["run_value_per_100", "rv_per_100", "rv100"],
    "rv": ["run_value", "rv"], "usage": ["pitch_usage", "usage"], "whiff": ["whiff_percent", "whiff_pct"], "woba": ["woba"],
}


def fetch(year):
    r = requests.get(URL.format(y=year), timeout=60, headers=HEAD)
    r.raise_for_status()
    df = pd.read_csv(io.BytesIO(r.content))
    df.columns = [str(c).strip().lower().lstrip("﻿") for c in df.columns]
    return df


def pick(df, names):
    for n in names:
        if n in df.columns:
            return n
    return None


def main():
    frames, missing = [], set()
    for y in sorted(SEASON_WEIGHTS):
        try:
            df = fetch(y)
        except Exception as e:  # noqa: BLE001
            print(f"{y}: 받지 못함 ({e})")
            continue
        idc = pick(df, ["player_id", "pitcher", "mlbam_id"])
        if idc is None:
            print(f"{y}: 선수 번호 열 없음. 받은 열: {', '.join(df.columns)}")
            continue
        out = pd.DataFrame({"player_id": df[idc], "year": y})
        for k, cands in COLS.items():
            c = pick(df, cands)
            if c is None:
                missing.add(k)
                out[k] = pd.NA
            else:
                out[k] = df[c]
        if "last_name" in df.columns:
            out["_name"] = (df.get("first_name", "").astype(str) + " " + df["last_name"].astype(str)).str.strip()
        print(f"{y}: {len(out)}행 / 열: {', '.join(df.columns)}")
        frames.append(out)
    if not frames:
        sys.exit("받은 데이터가 없습니다 (인터넷 또는 URL 확인)")
    res = pd.concat(frames, ignore_index=True)
    if missing:
        print("못 찾은 열(비워 둠):", ", ".join(sorted(missing)))
    # 부호 확인용: 투구 수 300 이상인 투수·구종의 rv100 상·하위
    chk = res[pd.to_numeric(res["pitches"], errors="coerce") >= 300].copy()
    chk["rv100"] = pd.to_numeric(chk["rv100"], errors="coerce")
    chk = chk.dropna(subset=["rv100"]).sort_values("rv100")
    show = [c for c in ("_name", "year", "pitch_type", "pitches", "rv100") if c in chk.columns]
    print("\nrv100 가장 낮은 5개:\n", chk[show].head(5).to_string(index=False))
    print("\nrv100 가장 높은 5개:\n", chk[show].tail(5).to_string(index=False))
    res = res.drop(columns=[c for c in ("_name",) if c in res.columns])
    res.to_csv("pitch_value.csv", index=False)
    print(f"\npitch_value.csv 저장: {len(res)}행")


if __name__ == "__main__":
    main()
