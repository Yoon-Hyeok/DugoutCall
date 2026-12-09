"""
28번 결과 후속 — 노이즈로 판명된 층의 대안을 같은 프레임에서 비교
------------------------------------------------------------
28번 결과: 회귀 모델 평균(L2)만 확실히 도움이고, 원본 스플릿·구장·투수별 3회전/투구수 보정은 오히려 정확도를 떨어뜨렸고,
최종 예측의 보정 기울기가 0.5 안팎(과신)이었다. 여기서는 대안을 하나씩 바꿔 가며 P2b(튜닝)에서 고르고 P3(최종)에서 확인한다.

비교하는 변형
  ① 스플릿 수축: 타자·투수 스플릿을 그 선수 전체 xwOBA 쪽으로 n/(n+K)만큼만 신뢰 (K 격자)
  ② 스플릿 vs 회귀 모델 혼합 비중 (앱 현재 0.5/0.5)
  ③ 구장: 구장 계수만(선수별 홈/원정 보정 제외) / 보정 없음
  ④ 3회전: 투수별 페널티 → 투수 공통(투수 내 비교로 구한 평균) 효과 × 배율
  ⑤ 투구수: 투수별 → 투수 공통(선발·불펜 따로) 곡선 × 배율
  ⑥ 전체 편차 수축: 최종 예측을 리그 평균 쪽으로 s배만 (s=1 이면 그대로)
  → 각 항목에서 P2b 최저 MSE 설정을 고르고, 그 설정들을 모두 합친 '추천 구성'을 P3에서 현재 앱 복제와 비교(제곱오차 차이 z)

    python 31_backtest_variants.py
입력: statcast_raw_*.parquet     산출물: backtest_variants.csv (참고용)
"""
import importlib
import numpy as np
import pandas as pd
from backtest_common import load_pa, period_cuts, split_periods, TARGET

B = importlib.import_module("28_backtest_layers")
lk = B.lk
FEATURES = B.FEATURES
APP = B.APP


def pair_delta_curve(s, key_cols, cond_a, cond_b, min_n=15):
    """투수 내 비교: (조건 a 평균 − 조건 b 평균)을 투수별로 구해 표본 조화평균으로 가중 평균 → 투수 공통 효과"""
    a = s[cond_a].groupby(key_cols)[TARGET].agg(["mean", "size"])
    b = s[cond_b].groupby(key_cols)[TARGET].agg(["mean", "size"])
    j = a.join(b, lsuffix="_a", rsuffix="_b", how="inner")
    j = j[(j["size_a"] >= min_n) & (j["size_b"] >= min_n)]
    if j.empty:
        return 0.0
    w = j["size_a"] * j["size_b"] / (j["size_a"] + j["size_b"])
    return float(((j["mean_a"] - j["mean_b"]) * w).sum() / w.sum())


def extra_tables(s, T):
    """수축 스플릿·투수 공통 효과 표 (s = 과거 구간 타석)"""
    X = {}
    s = s.copy(); s["est"] = s[TARGET]
    bh = s.groupby(["batter", "p_throws"]).agg(x=(TARGET, "mean"), n=(TARGET, "size"))
    ps = s.groupby(["pitcher", "stand"]).agg(x=(TARGET, "mean"), n=(TARGET, "size"))
    X["bh"], X["ps"] = bh, ps
    X["b_all"] = T["b_all"]
    X["p_all"] = B.grp_wmean(s, ["pitcher"])["v"]
    # 구장 효과: 실제 wOBA − xwOBA(타구 질로 예측한 값)의 구장별 평균 = xwOBA 가 잡지 못하는 구장 효과(담장·고도·외야 크기 등)
    hm = s[s["bat_home"] == 1].copy()
    hm["gap"] = hm["woba"] - hm[TARGET]
    gg = hm.groupby("home_team").agg(gap=("gap", "mean"), n=("gap", "size"))
    X["park_gap"] = gg
    X["park_gap_mean"] = float((gg["gap"] * gg["n"]).sum() / gg["n"].sum())
    # 상대전적(BvP): 타자-투수 맞대결 xwOBA 와 타석 수
    bp = s.groupby(["batter", "pitcher"]).agg(x=(TARGET, "mean"), n=(TARGET, "size"))
    X["bvp"] = bp
    # 투수 공통 3회전 효과(투수 내 비교)
    s["role"] = np.where(s["is_starter"], "S", "R")
    X["ttop_generic"] = pair_delta_curve(s, ["pitcher"], s["face_n"] >= 3, s["face_n"] <= 1)
    # 투수 공통 투구수 곡선: 15구 구간별, 선발/불펜 따로, 투수 내 신선(0~14구) 대비
    s["pcb"] = (s["pa_start_pitches"] // B.PC_BUCKET).astype(int).clip(upper=8)
    curve = {}
    for role in ("S", "R"):
        sr = s[s["role"] == role]
        for b in range(1, 9):
            curve[(role, b)] = pair_delta_curve(sr, ["pitcher"], sr["pcb"] == b, sr["pcb"] == 0)
    X["pc_generic"] = curve
    return X


class Design:
    """평가 구간의 타석별 입력 배열을 한 번 계산해 두고 설정(cfg)만 바꿔 가며 예측"""
    def __init__(self, ev, T, X, sc, m):
        self.ev = ev; self.T = T; self.X = X
        n = len(ev)
        self.y = ev["woba"].values
        self.lg = T["lg"]
        key_bh = pd.MultiIndex.from_arrays([ev["batter"].values, ev["p_throws"].values])
        key_ps = pd.MultiIndex.from_arrays([ev["pitcher"].values, ev["stand"].values])
        bh = X["bh"].reindex(key_bh); ps = X["ps"].reindex(key_ps)
        self.bh_x, self.bh_n = bh["x"].values, np.nan_to_num(bh["n"].values)
        self.ps_x, self.ps_n = ps["x"].values, np.nan_to_num(ps["n"].values)
        self.b_all = ev["batter"].map(X["b_all"]).values
        self.p_all = ev["pitcher"].map(X["p_all"]).values
        self.bh_min = ev["batter"].map(T["bh"].groupby(level=0).size()).values   # 사용 안 함(자리표시)
        self.bh_app = pd.Series(list(zip(ev["batter"], ev["p_throws"]))).map(T["bh"]).values
        self.ps_app = pd.Series(list(zip(ev["pitcher"], ev["stand"]))).map(T["ps"]).values
        F = lk.features_of(ev, T["prof"])[FEATURES]
        ok = F.notna().all(axis=1).values
        self.model = np.full(n, np.nan)
        if ok.any():
            self.model[ok] = m.predict(sc.transform(F.values[ok]))
        # 구장
        self.pf = ev["home_team"].map(T["pf"]).fillna(1.0).values
        bkey = pd.Series(list(zip(ev["batter"], ev["bat_home"])))
        brel = bkey.map(T["b_ha"]).values
        self.d_b = np.where(np.isnan(brel) | np.isnan(self.b_all), 0.0, 0.3 * (brel - ev["batter"].map(T["b_all"]).values))
        ph = 1 - ev["bat_home"].values
        prel = pd.Series(list(zip(ev["pitcher"], ph))).map(T["p_ha"]).values
        pbase = (pd.Series(list(zip(ev["pitcher"], [0] * n))).map(T["p_ha"]).values + pd.Series(list(zip(ev["pitcher"], [1] * n))).map(T["p_ha"]).values) / 2
        self.d_p = np.where(np.isnan(prel) | np.isnan(pbase), 0.0, 0.3 * (prel - pbase))
        # 3회전·투구수
        self.face3 = ev["face_n"].values >= 3
        self.tt_app = ev["pitcher"].map(T["ttop"]).fillna(0.0).values
        pcb = (ev["pa_start_pitches"] // B.PC_BUCKET).astype(int)
        dl = pd.Series(list(zip(ev["pitcher"], pcb))).map(T["pcd"]).fillna(0.0).values
        self.pc_app = np.clip(dl * 0.3, -0.025, 0.025)
        b8 = pcb.clip(upper=8).values
        role = np.where(ev["is_starter"].values, "S", "R")
        self.pc_gen = np.array([X["pc_generic"].get((r, b), 0.0) if b > 0 else 0.0 for r, b in zip(role, b8)])
        self.tf = B.today_features(ev).reindex(ev.index)
        self.is_st = ev["is_starter"].values
        gg = X["park_gap"]
        self.pgap = ev["home_team"].map(gg["gap"]).fillna(0.0).values
        self.pn = ev["home_team"].map(gg["n"]).fillna(0.0).values
        bk = pd.MultiIndex.from_arrays([ev["batter"].values, ev["pitcher"].values])
        bv = X["bvp"].reindex(bk)
        self.bvp_x, self.bvp_n = bv["x"].values, np.nan_to_num(bv["n"].values)
        self.ok = ~np.isnan(self.model)

    def predict(self, cfg):
        lg = self.lg
        # 스플릿
        K = cfg.get("split_K")
        if K is None:
            split = self.bh_app * self.ps_app / lg
        else:
            bx = np.where(np.isnan(self.bh_x), self.b_all, (self.bh_x * self.bh_n + self.b_all * K) / (self.bh_n + K))
            px = np.where(np.isnan(self.ps_x), self.p_all, (self.ps_x * self.ps_n + self.p_all * K) / (self.ps_n + K))
            split = bx * px / lg
        ws = cfg.get("w_split", 0.5)
        v = np.where(np.isnan(split), self.model, np.where(np.isnan(self.model), split, ws * split + (1 - ws) * self.model))
        # 구장
        pm = cfg.get("park", "app")
        if pm == "app":
            v = (v + self.d_b + self.d_p) * self.pf
        elif pm == "factor":
            v = v * self.pf
        elif pm in ("delta", "deltac"):           # 실제 wOBA − xwOBA 구장 평균을 표본 수축해 더함 (deltac: 리그 평균을 뺀 상대 차이)
            Kp = cfg.get("park_K", 5000)
            g_ = self.pgap - (self.X["park_gap_mean"] if pm == "deltac" else 0.0)
            v = v + g_ * self.pn / (self.pn + Kp)
        # 상대전적 블렌딩 (앱: pa/(pa+50))
        Kb = cfg.get("bvp_K")
        if Kb is not None:
            wb = np.where(self.bvp_n >= 3, self.bvp_n / (self.bvp_n + Kb), 0.0)
            v = np.where(wb > 0, v * (1 - wb) + np.nan_to_num(self.bvp_x) * wb, v)
        # 3회전
        tm, ts = cfg.get("ttop", "app"), cfg.get("ttop_scale", 1.0)
        if tm == "app":
            v = v + np.where(self.face3, self.tt_app * ts, 0.0)
        elif tm == "generic":
            v = v + np.where(self.face3, self.X["ttop_generic"] * ts, 0.0)
        # 투구수
        pm2, ps_ = cfg.get("pc", "app"), cfg.get("pc_scale", 1.0)
        if pm2 == "app":
            v = v + self.pc_app * ps_
        elif pm2 == "generic":
            v = v + self.pc_gen * ps_
        # 오늘 보정
        if cfg.get("today", True):
            v = B.apply_today(v, self.tf, self.is_st, APP)
        # 전체 편차 수축
        s = cfg.get("shrink", 1.0)
        return lg + s * (v - lg)

    def mse(self, cfg, idx=None):
        p = self.predict(cfg)
        m = self.ok if idx is None else (self.ok & idx)
        return float(np.mean((p[m] - self.y[m]) ** 2))


def z_vs(base_p, new_p, y, m):
    d = (new_p[m] - y[m]) ** 2 - (base_p[m] - y[m]) ** 2
    se = d.std() / np.sqrt(len(d))
    return float(d.mean()), float(se), float(d.mean() / se) if se > 0 else np.nan


def run():
    pitch, pa = load_pa()
    spin_col = "release_spin_rate" if "release_spin_rate" in pitch.columns else "release_spin"
    c1, c2 = period_cuts(pa)
    P1, P2, P3 = split_periods(pa, c1, c2)
    pit1, pit2, _ = split_periods(pitch, c1, c2)
    k = int(len(P2) * 2 / 3)
    P2a, P2b = P2.iloc[:k], P2.iloc[k:]
    print(f"구간: P1 ~{pd.Timestamp(c1).date()} / P2 ~{pd.Timestamp(c2).date()} / P3 이후 | 튜닝 평가 P2b {len(P2b):,} · 최종 P3 {len(P3):,}")

    T1 = B.build_tables(P1, pit1, spin_col)
    sc1, m1 = B.fit_model(T1, P2a)
    X1 = extra_tables(P1, T1)
    D = Design(P2b, T1, X1, sc1, m1)
    base_cfg = dict()
    base_mse = D.mse(base_cfg)
    print(f"\n[튜닝 P2b] 현재 앱 복제 MSE {base_mse:.6f} (타석 {int(D.ok.sum()):,}); 아래는 한 항목씩만 바꾼 값 (낮을수록 좋음)")
    rows = []
    best = {}

    def sweep(name, key_vals, cfg_of):
        res = []
        for lab, val in key_vals:
            res.append((D.mse(cfg_of(val)), lab, val))
        res.sort(key=lambda r: r[0])
        for mse, lab, _ in sorted(res, key=lambda r: str(r[1])):
            mark = " ◀ 최저" if mse == res[0][0] else ""
            print(f"  {name} {lab}: {mse:.6f} ({mse - base_mse:+.6f}){mark}")
            rows.append(dict(항목=name, 설정=lab, mse_P2b=mse, 대비=mse - base_mse))
        best[name] = res[0][2]

    print("① 스플릿 수축 K (원본=앱 현재)")
    sweep("스플릿K", [("원본", None)] + [(str(K), K) for K in (25, 50, 100, 200, 400, 800, 3000)], lambda v: dict(split_K=v))
    print("② 스플릿 혼합 비중 (스플릿 K=위 최적 기준)")
    sweep("스플릿비중", [(str(w), w) for w in (0.0, 0.15, 0.3, 0.5)], lambda v: dict(split_K=best["스플릿K"], w_split=v))
    print("③ 구장")
    print("   (구장 'delta' = 실제 wOBA − xwOBA 의 구장별 평균, 홈 타석 기준; 현재 앱의 구장 계수는 xwOBA 기반이라 구장 효과를 못 잡을 수 있음)")
    sweep("구장", [("앱(선수별 홈/원정 포함)", "app"), ("구장 계수만", "factor"), ("없음", "none")] + [(f"delta K={k}", ("delta", k)) for k in (3000, 10000)] + [(f"delta(리그평균 제외) K={k}", ("deltac", k)) for k in (3000, 10000, 30000)],
          lambda v: dict(split_K=best["스플릿K"], w_split=best["스플릿비중"], park=(v if isinstance(v, str) else v[0]), park_K=(v[1] if not isinstance(v, str) else 5000)))
    pk = best["구장"]
    stage = dict(split_K=best["스플릿K"], w_split=best["스플릿비중"], park=(pk if isinstance(pk, str) else pk[0]), park_K=(pk[1] if not isinstance(pk, str) else 5000))
    print("   ⑦ 상대전적(BvP) 블렌딩 K (None = 안 씀, 앱 현재 50)")
    sweep("BvP", [("안 씀", None)] + [(f"K={k}", k) for k in (25, 50, 100, 200, 500)], lambda v: dict(stage, bvp_K=v))
    stage["bvp_K"] = best["BvP"]
    print("④ 3회전 (투수 공통 효과 × 배율)")
    print(f"   (투수 공통 3회전 효과 = {X1['ttop_generic']:+.4f})")
    sweep("3회전", [("앱(투수별)", ("app", 1.0)), ("없음", ("none", 0.0))] + [(f"공통×{s}", ("generic", s)) for s in (0.5, 1.0, 1.5)],
          lambda v: dict(stage, ttop=v[0], ttop_scale=v[1]))
    t = best["3회전"]; stage.update(ttop=t[0], ttop_scale=t[1])
    print("⑤ 투구수 (선발·불펜 따로 구한 투수 공통 곡선 × 배율)")
    sweep("투구수", [("앱(투수별)", ("app", 1.0)), ("없음", ("none", 0.0))] + [(f"공통×{s}", ("generic", s)) for s in (0.5, 1.0, 1.5)],
          lambda v: dict(stage, pc=v[0], pc_scale=v[1]))
    t = best["투구수"]; stage.update(pc=t[0], pc_scale=t[1])
    print("⑥ 전체 편차 수축 s")
    sweep("수축s", [(str(s), s) for s in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4)], lambda v: dict(stage, shrink=v))
    stage["shrink"] = best["수축s"]
    print("\n[추천 구성]", {k_: v for k_, v in stage.items()})

    # ---- P3 최종 확인: 표는 P1+P2, 회귀는 P2 전체 ----
    sc2, m2 = B.fit_model(T1, P2)
    T12 = B.build_tables(pd.concat([P1, P2]), pd.concat([pit1, pit2]), spin_col)
    X12 = extra_tables(pd.concat([P1, P2]), T12)
    D3 = Design(P3, T12, X12, sc2, m2)
    ok = D3.ok
    y = D3.y
    pb, pn = D3.predict(dict()), D3.predict(stage)
    lg = D3.lg
    print(f"\n[최종 P3] 타석 {int(ok.sum()):,}")
    out = []
    for name, p in (("리그 평균", np.full(len(y), lg)), ("현재 앱 복제", pb), ("L2 회귀 모델만", np.where(np.isnan(D3.model), lg, D3.model)), ("추천 구성", pn)):
        rm, sl, co = B.metrics(p[ok], y[ok])
        print(f"  {name}: RMSE {rm:.5f} · 보정 기울기 {sl:.3f} · 상관 {co:.4f}")
        out.append(dict(구성=name, rmse=rm, slope=sl, corr=co))
    d, se, z = z_vs(pb, pn, y, ok)
    print(f"  추천 구성 vs 현재 앱 복제: 제곱오차 차이 {d:+.6f} (se {se:.6f}, z {z:+.2f}; 음수·|z|>2 = 추천 구성이 더 정확)")
    d2, se2, z2 = z_vs(np.full(len(y), lg), pn, y, ok)
    print(f"  추천 구성 vs 리그 평균:   제곱오차 차이 {d2:+.6f} (se {se2:.6f}, z {z2:+.2f})")
    pd.DataFrame(rows).to_csv("backtest_variants.csv", index=False)
    pd.DataFrame(out).to_csv("backtest_variants_final.csv", index=False)
    print("\n저장됨: backtest_variants.csv, backtest_variants_final.csv")
    print("주의: 이 백테스트의 구장·3회전·투구수 층은 앱 값의 단순화 복제입니다. 어느 방향이 낫다는 결론은 믿을 만하지만, 앱에 옮길 때는 같은 방식(수축·공통 곡선)으로 구현해야 합니다.")


if __name__ == "__main__":
    run()
