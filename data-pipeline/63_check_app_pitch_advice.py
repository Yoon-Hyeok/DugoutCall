"""
앱 코드(src/pitchAdvice.js) ↔ 검증 로직 일치 확인
------------------------------------------------------------
53~62번 검증은 파이썬으로 앱의 규칙을 다시 짠 것이다. 앱의 JS 가 그 규칙과 실제로 같은 결과를 내는지는 보지 않았다.
이 스크립트는 같은 입력(src/data/*.json)으로 ① 파이썬에서 규칙을 독립 구현해 계산하고 ② node 로 앱의 recommend() 를 돌린 뒤 둘을 비교한다.
  · 비교 항목: 노릴 공/참을 공/던질 공/피할 공 목록, 구종별 예상 비율·가치·스윙당 가치·지수, 코스 추천 존 목록
  · 무작위(고정 시드) 타자×투수×좌우×카운트×공격/수비 조합 N개, 일부는 '오늘 던진 구종'(todayMix) 포함
원본 Statcast 데이터는 필요 없다. node 가 설치돼 있어야 한다.
실행:  python 63_check_app_pitch_advice.py [조합수=1500]        (data-pipeline 폴더에서)
"""
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "src" / "data"
rd = lambda f: json.load(open(D / f"{f}.json", encoding="utf-8"))
ARS, MIX, PZ = rd("pitcher_arsenal"), rd("pitcher_count_mix"), rd("pitcher_pitch_zone")
PM, BM, LG = rd("pitcher_pitch_metrics"), rd("batter_pitch_metrics"), rd("league_pitch_metrics")
LZ = rd("league_zone")

# ---- 앱 상수 (pitchAdvice.js 와 같아야 함)
SHRINK_MIX, TODAY_K, MIN_USAGE, MIN_ZONE = 60, 10, 0.03, 0.06
SHRINK_METRIC = {"dmg": 250, "whiff": 120, "gb": 150, "air": 150, "k": 600, "bip": 150, "swing": 120}
METRICS = ["dmg", "whiff", "gb", "air", "k", "bip", "swing"]


def bucket_of(b, s):
    if b == 0 and s == 0: return "start"
    if b == 3 and s == 2: return "full"
    if s == 2: return "two_strike"
    if b == 3: return "three_ball"
    if s > b: return "ahead"
    if s == b: return "even"
    return "behind"


def ratio(ent, la, m):
    if not la or not la.get(m): return 1.0
    if not ent or ent.get("n") is None: return 1.0
    k = SHRINK_METRIC.get(m, 150)
    return (ent["n"] * ent[m] + k * la[m]) / (ent["n"] + k) / la[m]


def share(tbl):
    tot = sum(o.get("n", 0) for o in tbl.values())
    return {k: (o.get("n", 0) / tot if tot else 0.0) for k, o in tbl.items()}


def predict_mix(pid, side, bucket, today):
    ars = ARS.get(pid, {}); lgB = LG.get(bucket, {}); lgA = LG["all"]
    sB, sA = share(lgB), share(lgA)
    prior = {}
    for k, a in ars.items():
        tilt = sB[k] / sA[k] if sA.get(k, 0) > 0 and sB.get(k) is not None else 1
        prior[k] = a * (tilt or 1)
    t = sum(prior.values()); prior = {k: (v / t if t else 0) for k, v in prior.items()}
    cell = MIX.get(pid, {}).get(side, {}).get(bucket)
    n = cell["n"] if cell else 0
    cm = cell["mix"] if cell else {}
    keys = list(prior) + [k for k in cm if k not in prior]
    mix = {k: (n * cm.get(k, 0) + SHRINK_MIX * prior.get(k, 0)) / (n + SHRINK_MIX) for k in keys}
    t = sum(mix.values()); mix = {k: (v / t if t else 0) for k, v in mix.items()}
    todayN = 0
    if today:
        aTot = sum(ars.values()); todayN = sum(today.get(k, 0) for k in ars)
        if todayN > 0 and aTot > 0:
            for k in mix:
                a = ars.get(k, 0) / aTot
                if a > 0: mix[k] *= (today.get(k, 0) + TODAY_K * a) / (todayN + TODAY_K) / a
            t = sum(mix.values()); mix = {k: (v / t if t else 0) for k, v in mix.items()}
    return mix, ars


def pitch_value(bid, pid, typ, bucket):
    la = LG["all"].get(typ); lb = LG.get(bucket, {}).get(typ) or la
    if not la or not lb: return None
    B = BM.get(bid, {}).get(typ); P = PM.get(pid, {}).get(typ)
    m = {k: (lb.get(k) if lb.get(k) is not None else la.get(k, 0)) * ratio(B, la, k) * ratio(P, la, k) for k in METRICS}
    dec = m["whiff"] + m["bip"]
    return {"value": m["dmg"], "swingValue": m["dmg"] / max(dec, 0.03), "swing": dec}


def zones(mode, pid, typ):
    u = PZ.get(pid, {}).get(typ)
    if not u: return []
    rows = [z for z, v in sorted(u.items(), key=lambda kv: int(kv[0])) if v >= MIN_ZONE and int(z) <= 9]
    if not rows: return []
    if all(z in LZ for z in rows):
        rows.sort(key=lambda z: LZ[z], reverse=(mode == "offense"))   # 안정 정렬
    return rows[:3]


def recommend(c):
    bucket = bucket_of(c["balls"], c["strikes"]); pid, bid = c["pitcherId"], c["batterId"]
    if not LG.get("all"): return {"ok": False}
    mix, ars = predict_mix(pid, c["side"], bucket, c.get("todayMix"))
    rows = []
    for t in [k for k in mix if mix[k] > 0]:
        v = pitch_value(bid, pid, t, bucket)
        if v: rows.append({"type": t, "p": mix[t], **v})
    if not rows: return {"ok": False}
    pt = sum(r["p"] for r in rows)
    for r in rows: r["p"] /= pt
    off = c["mode"] == "offense"
    val = lambda r: r["swingValue"] if off else r["value"]
    wt = lambda r: r["p"] * r["swing"] if off else r["p"]
    den = sum(wt(r) for r in rows) or 1
    vbar = sum(wt(r) * val(r) for r in rows) / den
    for r in rows:
        r["edge"] = val(r) - vbar
        r["index"] = round(val(r) / vbar * 100) if vbar > 0.01 else None
    cand = [r for r in rows if r["p"] >= MIN_USAGE]
    out = {"ok": True, "rows": rows}
    if off:
        out["look"] = [r["type"] for r in sorted([r for r in cand if r["edge"] > 0], key=lambda r: -r["p"] * r["edge"])[:2]]
        out["avoid"] = [r["type"] for r in sorted([r for r in cand if r["edge"] < 0], key=lambda r: r["p"] * r["edge"])[:2]]
        out["throw"] = []
        focus = out["look"]
    else:
        out["throw"] = [r["type"] for r in sorted(cand, key=lambda r: r["value"])[:3]]
        out["avoid"] = [r["type"] for r in sorted(cand, key=lambda r: -r["value"])[:1]]
        out["look"] = []
        focus = out["throw"][:1]
    out["zones"] = [f"{t}:{z}" for t in focus for z in zones(c["mode"], pid, t)]   # 앱과 같은 형식 "구종:존"
    return out


N = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
rnd = random.Random(2026)
pids = [p for p in ARS if p in PM and p in MIX]
bids = list(BM)
combos = []
for _ in range(N):
    pid = rnd.choice(pids); today = None
    if rnd.random() < 0.3:
        today = {k: rnd.randint(0, 12) for k in ARS[pid]}
    combos.append({"mode": rnd.choice(["offense", "defense"]), "balls": rnd.randint(0, 3), "strikes": rnd.randint(0, 2), "side": rnd.choice(["L", "R"]),
                   "batterId": rnd.choice(bids), "pitcherId": pid, "todayMix": today})

with tempfile.TemporaryDirectory() as td:
    fi, fo = Path(td) / "in.json", Path(td) / "out.json"
    fi.write_text(json.dumps(combos))
    r = subprocess.run(["node", str(ROOT / "scripts" / "dump_pitch_advice.mjs"), str(fi), str(fo)], capture_output=True, text=True, cwd=ROOT)
    if r.returncode != 0:
        raise SystemExit("node 실행 실패:\n" + r.stderr)
    app = json.loads(fo.read_text())

bad = {"ok": 0, "look": 0, "avoid": 0, "throw": 0, "zones": 0, "rows": 0, "num": 0}
maxdiff = 0.0
shown = 0
for c, a in zip(combos, app):
    e = recommend(c)
    if e["ok"] != a["ok"]:
        bad["ok"] += 1; continue
    if not e["ok"]: continue
    for k in ("look", "avoid", "throw", "zones"):
        if e[k] != a[k]:
            bad[k] += 1
            if shown < 5: shown += 1; print("불일치", k, c["mode"], c["balls"], c["strikes"], c["batterId"], c["pitcherId"], "파이썬", e[k], "앱", a[k])
    em, am = {r["type"]: r for r in e["rows"]}, {r["type"]: r for r in a["rows"]}
    if set(em) != set(am): bad["rows"] += 1; continue
    for t in em:
        for k in ("p", "value", "swingValue"):
            maxdiff = max(maxdiff, abs(em[t][k] - am[t][k]))
            if abs(em[t][k] - am[t][k]) > 1e-9: bad["num"] += 1
        if em[t]["index"] != am[t]["index"] and not (em[t]["index"] is not None and am[t]["index"] is not None and abs(em[t]["index"] - am[t]["index"]) <= 0): bad["num"] += 1

print(f"비교한 조합 {len(combos):,}개 (오늘 투구 포함 {sum(1 for c in combos if c['todayMix']):,}개)")
print(f"  추천 가능 여부 불일치 {bad['ok']} · 노릴 공 {bad['look']} · 참을/피할 공 {bad['avoid']} · 던질 공 {bad['throw']} · 코스 {bad['zones']} · 구종 목록 {bad['rows']} · 숫자(1e-9 초과) {bad['num']}")
print(f"  구종별 비율·가치·스윙당 가치의 최대 차이 {maxdiff:.2e}")
print("\n끝. 모든 항목이 0이면 앱 코드가 검증에 쓴 규칙과 같은 결과를 낸다.")
