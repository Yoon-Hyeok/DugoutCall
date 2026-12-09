"""
2023~2026 4개 시즌 Statcast 원자료 다운로드
------------------------------------------------------------
연도별로 따로 받아 각각 parquet로 저장합니다(한 번에 다 받다 실패하면 처음부터
다시 받아야 하는 걸 피하기 위해). season_weighting.load_combined_statcast()가
이 파일들을 자동으로 합쳐서 읽습니다.

    pip install pybaseball pandas pyarrow

실행:
    python 01_download_multiseason.py            # 아직 없는 시즌만 받음 (이미 parquet 가 있으면 건너뜀)
    python 01_download_multiseason.py 2026       # 특정 시즌만 (있어도 다시 받음)
    python 01_download_multiseason.py all        # 전부 다시 받음
"""
import pybaseball as pb
from season_weighting import SEASON_WEIGHTS

pb.cache.enable()

# 각 시즌 정규시즌 대략 범위. 필요하면 조정하세요.
SEASONS = [
    ("2023-03-30", "2023-10-01"),
    ("2024-03-28", "2024-09-30"),
    ("2025-03-27", "2025-09-28"),
    ("2026-03-25", "2026-09-27"),   # 2026 정규시즌 (개막전 3/25 ~ 9/27)
]

import os
import sys

# 인자: 없으면 parquet 가 없는 시즌만 / 연도(들)이면 그 시즌만 강제로 / all 이면 전부
args = [a for a in sys.argv[1:]]
force_all = "all" in args
force_years = {a for a in args if a.isdigit()}

for start, end in SEASONS:
    year = start[:4]
    fname = f"statcast_raw_{year}.parquet"
    if os.path.exists(fname) and not force_all and year not in force_years:
        print(f"\n{year}: {fname} 이미 있어서 건너뜁니다 (다시 받으려면 `python 01_download_multiseason.py {year}`)")
        continue
    if force_years and year not in force_years and not force_all:
        continue
    print(f"\n다운로드 중: {start} ~ {end}")
    df = pb.statcast(start_dt=start, end_dt=end, verbose=True)
    df = df[df["game_type"] == "R"].copy() if "game_type" in df.columns else df
    df.to_parquet(fname, index=False)
    print(f"  저장됨: {fname} ({df.shape[0]}행)")

print("\n모든 시즌 다운로드 완료.")
print("시즌별 가중치:", SEASON_WEIGHTS, "(이후 스크립트가 이 가중치로 자동 반영합니다)")
print("다음으로 02_team_assignment_recent.py 부터 순서대로 실행하세요.")
