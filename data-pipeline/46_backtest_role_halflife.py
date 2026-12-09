"""
투수 보직 판정(선발/마무리/중간계투) 반감기 비교
------------------------------------------------------------
질문: 09번은 등판 날짜에 지수감쇠(반감기 60일)를 줘서 보직을 정한다. 60일이 맞는가? (백테스트로 정한 값이 아님)
      보직은 앱의 투구수 기준(선발·중간·마무리별), 선발 조기 교체 억제, 새 이닝 교체 검토 등에 쓰인다.

방법
  · 기준일 t 마다 t 이전 경기만으로 09번과 같은 규칙(같은 문턱값)으로 보직을 정하고, 반감기만 바꾼다: 30 / 60 / 90 / 120 / 180 / 270일 / 감쇠 없음.
  · 정답: t 이후 21일 동안 그 투수의 실제 등판 기록으로 같은 규칙을 적용(등판 2회 이상): 선발 = 선발 등판 비율 ≥ 0.5, 마무리 = 마지막 투수 비율 ≥ 0.4 이고 등판 3회 이상(선발 아님), 나머지 = 중간계투.
  · 기준일은 각 시즌(첫 시즌은 학습 전용)의 개막 +7일부터 14일 간격. 시즌 초(개막 후 30일 이내)와 나머지를 나눠 본다.
  · 평가 = 세 보직 정확도(분류되지 않은 투수는 앱에서 '불펜' 취급이라 중간계투로 계산. 'acc*'는 분류 안 됨 = 오답으로 계산한 값), 선발·마무리의 정밀도/재현율. d 는 60일 대비 정확도 차이(양수면 더 정확), z 는 같은 (기준일, 투수) 쌍 단위 짝지은 차이의 t 값.
주의: 문턱값(가중 선발 3회, 가중 등판 8회)은 60일 기준 가중 합이라 반감기를 바꾸면 의미가 달라지고, 감쇠가 강할수록 문턱을 넘기 어렵다.
      같은 투수가 여러 기준일에 중복되므로 z 는 실제보다 낙관적이다. 차이가 작으면 값을 바꿀 근거가 없다.

    python 46_backtest_role_halflife.py
입력: statcast_raw_*.parquet     산출물: 없음 (화면 출력)
"""
import numpy as np
import pandas as pd
from backtest_common import load_pa

HALF_LIVES = [30, 60, 90, 120, 180, 270, None]
CUR = 60
MIN_STARTS_W, MIN_PITCHES_PER_START, MIN_CLOSER_APP_W = 3.0, 50, 8.0   # 09번과 같은 문턱값
WINDOW_DAYS, STEP_DAYS, OPEN_PLUS = 21, 14, 7


def game_table(pitch):
    """(경기, 투수) 단위: 날짜, 선발 여부, 마지막 투수 여부, 투구수"""
    d = pitch.sort_values(["game_pk", "fielding_team", "at_bat_number", "pitch_number"])
    g = d.groupby(["game_pk", "fielding_team"])
    d = d.assign(_first=g.cumcount() == 0, _last=g.cumcount(ascending=False) == 0)
    t = d.groupby(["game_pk", "pitcher"]).agg(date=("game_date", "first"), is_start=("_first", "max"),
                                              is_finish=("_last", "max"), pitches=("pitch_number", "size")).reset_index()
    return t


def roles_from(G, now, half):
    """09번과 같은 규칙. G: now 이전 경기들. 반환: 투수별 보직(appearances_w ≥ 1.5 만)"""
    age = (now - G["date"]).dt.days.values
    w = np.ones(len(G)) if half is None else 0.5 ** (age / half)
    G = G.assign(w=w)
    app = G.groupby("pitcher")["w"].sum().rename("app_w")
    st = G[G["is_start"]].groupby("pitcher")["w"].sum().rename("starts_w")
    fin = G[G["is_finish"]].groupby("pitcher")["w"].sum().rename("fin_w")
    S = G[G["is_start"]]
    pps = (S.assign(x=S["pitches"] * S["w"]).groupby("pitcher")["x"].sum() / S.groupby("pitcher")["w"].sum()).rename("pps")
    R = pd.concat([app, st, fin, pps], axis=1)
    R[["starts_w", "fin_w"]] = R[["starts_w", "fin_w"]].fillna(0)
    R["start_rate"] = R["starts_w"] / R["app_w"]
    R["finish_rate"] = R["fin_w"] / R["app_w"]
    starter = (R["start_rate"] >= 0.5) & (R["starts_w"] >= MIN_STARTS_W) & (R["pps"].fillna(0) >= MIN_PITCHES_PER_START)
    closer = (R["app_w"] >= MIN_CLOSER_APP_W) & (R["finish_rate"] >= 0.4)
    role = np.where(starter, "선발", np.where(closer, "마무리", "중간계투"))
    R["role"] = role
    return R[R["app_w"] >= 1.5]["role"]


def truth_from(W):
    """정답 구간 W(경기 목록)에서 등판 2회 이상 투수의 실제 보직"""
    g = W.groupby("pitcher").agg(app=("pitches", "size"), st=("is_start", "sum"), fin=("is_finish", "sum"))
    g = g[g["app"] >= 2]
    starter = g["st"] / g["app"] >= 0.5
    closer = (~starter) & (g["app"] >= 3) & (g["fin"] / g["app"] >= 0.4)
    return pd.Series(np.where(starter, "선발", np.where(closer, "마무리", "중간계투")), index=g.index)


def collect(G):
    dates = G["date"]
    seasons = sorted(dates.dt.year.unique())
    rows = []
    for yr in seasons[1:]:
        yd = dates[dates.dt.year == yr]
        t = yd.min() + pd.Timedelta(days=OPEN_PLUS)
        end = yd.max() - pd.Timedelta(days=WINDOW_DAYS)
        open_day = yd.min()
        while t <= end:
            W = G[(G["date"] >= t) & (G["date"] < t + pd.Timedelta(days=WINDOW_DAYS))]
            tr = truth_from(W)
            past = G[G["date"] < t]
            for h in HALF_LIVES:
                pr = roles_from(past, t, h)
                common = tr.index
                rows.append(pd.DataFrame({"t": t, "season": yr, "early": (t - open_day).days <= 30, "half": 0 if h is None else h,
                                          "pitcher": common, "truth": tr.values,
                                          "pred": pr.reindex(common).values}))
            t += pd.Timedelta(days=STEP_DAYS)
    return pd.concat(rows, ignore_index=True)


def summarize(R, label):
    print(f"\n[{label}]  (기준일, 투수) 쌍 {R[R['half'] == CUR].shape[0]:,}개 / 정답 보직 분포: "
          + " ".join(f"{k} {v}" for k, v in R[R['half'] == CUR]["truth"].value_counts().items()))
    base = R[R["half"] == CUR].set_index(["t", "pitcher"])
    base_ok = (base["pred"].fillna("중간계투") == base["truth"]).astype(float)
    base_ok_strict = (base["pred"] == base["truth"]).astype(float)
    print(f"  {'반감기':<10}{'분류된 비율':>10}{'정확도':>9}{'d':>9}{'z':>7}{'acc*':>8}{'선발 P':>9}{'선발 R':>8}{'마무리 P':>10}{'마무리 R':>9}")
    for h in HALF_LIVES:
        k = 0 if h is None else h
        S = R[R["half"] == k].set_index(["t", "pitcher"])
        cls = S["pred"].notna()
        ok = (S["pred"].fillna("중간계투") == S["truth"]).astype(float)     # 분류 안 된 투수는 앱에서 '불펜' 취급
        strict = (S["pred"] == S["truth"]).astype(float)
        d = (ok - base_ok.reindex(ok.index)).dropna()
        z = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if k != CUR and d.std() > 0 else float("nan")

        def pr(role):
            p = (S["pred"] == role)
            tp = int((p & (S["truth"] == role)).sum())
            prec = tp / p.sum() if p.sum() else float("nan")
            rec = tp / (S["truth"] == role).sum() if (S["truth"] == role).sum() else float("nan")
            return prec, rec
        sp, sr = pr("선발"); cp, cr = pr("마무리")
        name = "감쇠 없음" if h is None else f"{h}일" + (" (현재)" if h == CUR else "")
        print(f"  {name:<10}{cls.mean():>10.3f}{ok.mean():>9.4f}{(ok.mean() - base_ok.mean()):>9.4f}{z:>7.2f}{strict.mean():>8.4f}{sp:>9.3f}{sr:>8.3f}{cp:>10.3f}{cr:>9.3f}")


def run():
    pitch, _ = load_pa()
    G = game_table(pitch)
    print(f"(경기, 투수) 행 {len(G):,}개, 시즌 {sorted(G['date'].dt.year.unique())}")
    R = collect(G)
    for yr in sorted(R["season"].unique()):
        S = R[R["season"] == yr]
        summarize(S, f"{yr} 시즌 전체")
        summarize(S[S["early"]], f"{yr} 시즌 초(개막 후 30일 이내)")
    summarize(R, "전체")


if __name__ == "__main__":
    run()
