"""
여러 시즌(2023~2026) 데이터를 합칠 때 최근 시즌에 더 큰 가중치를 주기 위한 공용 유틸리티.
파이프라인 스크립트들이 이 모듈을 import해서 씁니다.
"""
import pandas as pd
import numpy as np
import os
import shutil
from pathlib import Path

# ---- CSV 자동 동기화 -------------------------------------------------------------
# 이 모듈을 import 하는 모든 스크립트에서 DataFrame.to_csv("파일명.csv") 로 현재 폴더에 저장하면
# 저장소의 data/ 폴더에도 같은 파일이 자동으로 복사됩니다 (수작업 복사 불필요).
#   - 끄려면 환경변수 DUGOUT_NO_SYNC=1, 다른 폴더로 보내려면 DUGOUT_DATA_DIR=/경로
#   - 현재 폴더가 곧 data/ 이면(또는 경로가 폴더를 포함하면) 복사하지 않습니다.
DATA_DIR = Path(os.environ.get("DUGOUT_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))


def sync_to_data(path):
    """현재 폴더에 저장된 결과 파일을 data/ 에도 복사. 실패해도 파이프라인은 계속 진행."""
    if os.environ.get("DUGOUT_NO_SYNC") == "1":
        return
    try:
        src = Path(path)
        if src.parent != Path(".") or not src.is_file():
            return
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        dst = DATA_DIR / src.name
        if dst.resolve() == src.resolve():
            return
        shutil.copyfile(src, dst)
        print(f"  -> data/{src.name} 에도 저장")
    except Exception as e:   # 동기화 실패가 계산을 멈추면 안 됨
        print(f"  (data/ 복사 실패: {e})")


_orig_to_csv = pd.DataFrame.to_csv


def _to_csv_synced(self, path_or_buf=None, *args, **kwargs):
    result = _orig_to_csv(self, path_or_buf, *args, **kwargs)
    if isinstance(path_or_buf, (str, os.PathLike)) and str(path_or_buf).lower().endswith(".csv"):
        sync_to_data(path_or_buf)
    return result


pd.DataFrame.to_csv = _to_csv_synced

# 시즌별 가중치: 최근 시즌일수록 크게. 43번 백테스트에서 균등·완만·가파름·최근 1시즌만과 비교했을 때
# 어느 쪽도 유의하게 낫지 않아(차이는 RMSE 0.0001 미만) 이 값을 유지합니다. 바꾸면 43번으로 다시 확인하세요.
SEASON_WEIGHTS = {2023: 0.25, 2024: 0.5, 2025: 0.75, 2026: 1.0}


def add_season_weight(df, date_col="game_date"):
    """date_col에서 연도를 뽑아 season, season_weight 컬럼을 추가합니다."""
    df = df.copy()
    df["season"] = pd.to_datetime(df[date_col]).dt.year
    df["season_weight"] = df["season"].map(SEASON_WEIGHTS).fillna(1.0)
    return df


def weighted_groupby_mean(df, group_cols, value_col, weight_col="season_weight", min_weight=0.0):
    """
    df.groupby(group_cols)[value_col].mean() 의 가중치 버전.
    결과 컬럼명은 value_col 그대로, n(비가중 표본 수)과 total_weight(가중 표본 크기)도 같이 반환합니다.
    min_weight: 이 값 미만인 그룹은 표본 부족으로 보고 제외.
    """
    d = df.dropna(subset=[value_col]).copy()
    if len(d) == 0:
        return pd.DataFrame(columns=group_cols + [value_col, "n", "total_weight"])
    d["_wv"] = d[value_col].astype(float) * d[weight_col]
    g = d.groupby(group_cols).agg(
        _wv_sum=("_wv", "sum"),
        total_weight=(weight_col, "sum"),
        n=(value_col, "count"),
    ).reset_index()
    g = g[g["total_weight"] > min_weight].copy()
    g[value_col] = g["_wv_sum"] / g["total_weight"]
    return g.drop(columns=["_wv_sum"])


def weighted_groupby_rate(df, group_cols, bool_col, weight_col="season_weight", min_weight=0.0):
    """0/1 또는 True/False 컬럼의 그룹별 가중 비율. weighted_groupby_mean과 동일한 방식."""
    d = df.copy()
    d[bool_col] = d[bool_col].astype(float)
    return weighted_groupby_mean(d, group_cols, bool_col, weight_col, min_weight)


def wavg(values, weights):
    """반복문 안에서 바로 쓰는 간단한 가중평균. 표본 없으면 None."""
    import numpy as np
    mask = values.notna() if hasattr(values, "notna") else ~np.isnan(values)
    v = np.asarray(values)[mask]
    w = np.asarray(weights)[mask]
    if len(v) == 0 or w.sum() == 0:
        return None
    return float(np.average(v, weights=w))


def load_combined_statcast(min_seasons=1):
    """
    statcast_raw_2023.parquet / _2024 / _2025 / _2026 (01번 스크립트 산출물) 또는
    statcast_raw_2023_2026_combined.parquet 중 있는 것을 읽어 하나로 합치고
    season/season_weight 컬럼이 없으면 붙여서 반환합니다.
    """
    import glob
    combined = sorted(glob.glob("statcast_raw_*combined*.parquet"))
    if combined:
        df = pd.read_parquet(combined[-1])
    else:
        # 정확히 statcast_raw_YYYY.parquet 형태만 매칭 (옛날 버전의 statcast_raw_20250327_20250928.parquet
        # 같은 긴 날짜범위 파일명은 같은 데이터를 중복으로 갖고 있을 수 있어 제외합니다)
        yearly = sorted(glob.glob("statcast_raw_20[0-9][0-9].parquet"))
        if not yearly:
            raise SystemExit("statcast_raw_*.parquet 파일이 없습니다. 01_download_multiseason.py를 먼저 실행하세요.")
        df = pd.concat([pd.read_parquet(f) for f in yearly], ignore_index=True)
    if "season" not in df.columns or "season_weight" not in df.columns:
        df = add_season_weight(df)
    # 안전장치: 혹시 소스 파일이 겹치거나 중복 다운로드돼도 여기서 한 번 더 걸러냄
    key_cols = [c for c in ["game_pk", "pitcher", "at_bat_number", "pitch_number"] if c in df.columns]
    if key_cols:
        before = len(df)
        df = df.drop_duplicates(subset=key_cols)
        removed = before - len(df)
        if removed > 0:
            print(f"경고: 중복 투구 {removed}행을 발견해서 제거했습니다 (원본 파일이 겹쳤을 수 있어요).")
    n_seasons = df["season"].nunique()
    if n_seasons < min_seasons:
        print(f"경고: 시즌이 {n_seasons}개뿐입니다 (요청: {min_seasons}개 이상). 그래도 계속 진행합니다.")
    print(f"로드됨: {df.shape[0]}행, 시즌 {sorted(df['season'].unique())}, 가중치 {SEASON_WEIGHTS}")
    return df
