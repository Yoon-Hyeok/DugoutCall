"""
상황 중요도(Leverage Index) 표 생성
------------------------------------------------------------
이닝·초/말·아웃·주자 8가지·점수차 조합마다 "이 타석 하나가 승리확률을 얼마나 흔드는가"를 계산해
평균 상황 = 1.0 이 되도록 맞춘 표(LI)를 만든다.

방법 (Tom Tango 의 LI 정의와 같은 방식, 표는 모델로 직접 계산)
  1) 타석 결과(삼진·볼넷·안타·장타·홈런·땅볼·뜬공)의 리그 평균 확률과 주자 진루 규칙으로 아웃·주자 상태 전이를 정의
  2) 반 이닝 안에서 남은 득점 분포를 구함
  3) 이닝 끝에서 거꾸로 계산해 모든 상태의 홈팀 승리확률(WE)을 구함
  4) LI = (그 상태에서 타석 결과별 승리확률 변화 절댓값의 기댓값) / (경기 전체 타석 평균)
  5) 앱의 기존 점수 단계(3·6·8·10·13)에 대응하는 LI 경계값(anchors)도 함께 저장
     · 3점: 옛 점수 방식과 같은 비율의 상황이 걸리도록 맞춤(분위수 일치)
     · 6·8·10·13점: 일반적인 LI 구간에 맞춰 직접 지정(FIXED_ANCHORS)
         6점 = LI 0.85 (일반 Low/Medium 경계), 8점 = LI 2.0 (일반 High 시작, 상위 약 11%),
         10점 = LI 2.5 (대주자·대수비 '추천' 기준, 상위 약 6%), 13점 = LI 4.0 (상위 약 1.4%)

    python 23_leverage_table.py
입력: 없음(순수 계산)      산출물: ../src/data/leverage.json
검증: 38_validate_leverage.py 로 Statcast 실제 승리확률 변화와 비교(상태별 순위 상관 0.995, 가중 기울기 1.06, 앱 단계별 모델 LI ≈ 실제 LI).
한계: 타석 확률은 리그 평균으로 고정(타자·투수 무관), 연장 무사 2루 주자 규칙 미반영, 12회 이후는 12회 표를 사용.
"""
import json
import os
import numpy as np

# ---- 설정 ---------------------------------------------------------------
MAX_INN = 12          # 표에 담는 최대 이닝 (13회 이상은 12회 값 사용)
D = 12                # 점수차 범위 ±D (홈 − 원정), 넘으면 잘라서 사용
RMAX = 14             # 반 이닝 득점 분포 최대 득점(넘으면 마지막 칸에 합침)
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "data", "leverage.json")

# 점수 경계는 분위수 일치 대신 LI 값으로 직접 지정 (3점만 옛 점수와 같은 비율)
FIXED_ANCHORS = {6: 0.85, 8: 2.0, 10: 2.5, 13: 4.0}

# 타석 결과 확률 (MLB 평균 근사)
P = {"K": 0.225, "BB": 0.085, "1B": 0.145, "2B": 0.044, "3B": 0.004, "HR": 0.030, "GO": 0.165, "FO": 0.302}
DP_RATE = 0.50        # 1루 주자 있고 2아웃 미만 땅볼 중 병살 비율
SF_RATE = 0.55        # 3루 주자 있고 2아웃 미만 뜬공 중 득점 비율
GO_SCORE = 0.50       # 땅볼로 3루 주자 득점(2아웃 미만, 강제 아님)
SINGLE_2ND_SCORES = 0.60

assert abs(sum(P.values()) - 1) < 1e-9

pop = lambda b: (b & 1) + ((b >> 1) & 1) + ((b >> 2) & 1)


def transitions(o, b):
    """(o, b) 에서 가능한 타석 결과 → [(확률, 새 아웃, 새 주자, 득점)]"""
    first, second, third = bool(b & 1), bool(b & 2), bool(b & 4)
    out = []

    def add(p, no, nb, r):
        if p > 0:
            out.append((p, no, nb, r))

    add(P["K"], o + 1, b, 0)
    # 볼넷: 강제 진루
    if first and second and third:
        add(P["BB"], o, 7, 1)
    elif first and second:
        add(P["BB"], o, 7, 0)
    elif first:
        add(P["BB"], o, b | 2, 0)
    else:
        add(P["BB"], o, b | 1, 0)
    # 1루타: 3루 주자 득점, 2루 주자 득점(60%) 또는 3루, 1루 주자 2루
    for pr, sc2 in ((P["1B"] * SINGLE_2ND_SCORES, True), (P["1B"] * (1 - SINGLE_2ND_SCORES), False)):
        r = int(third)
        nb = 1
        if first:
            nb |= 2
        if second:
            if sc2:
                r += 1
            else:
                nb |= 4
        add(pr, o, nb, r)
    # 2루타: 3루·2루 주자 득점, 1루 주자 3루
    add(P["2B"], o, 2 | (4 if first else 0), int(third) + int(second))
    add(P["3B"], o, 4, pop(b))
    add(P["HR"], o, 0, pop(b) + 1)
    # 땅볼
    if o < 2:
        if first:
            # 병살: 타자·1루 주자 아웃, 나머지 진루 (0아웃이면 3루 주자 득점)
            r = 0
            nb = 0
            if second:
                nb |= 4
            if third and o == 0:
                r += 1
            elif third:
                nb |= 4
            if o + 2 < 3:
                add(P["GO"] * DP_RATE, o + 2, nb, r)
            else:
                add(P["GO"] * DP_RATE, 3, 0, 0)
        gp = P["GO"] * ((1 - DP_RATE) if first else 1)
        # 일반 땅볼: 강제 진루 + 3루 주자 득점(50%) + 2루 주자 3루
        for pr, sc3 in ((gp * GO_SCORE, True), (gp * (1 - GO_SCORE), False)):
            forced3 = first and second and third
            third_scores = third and (sc3 or forced3)
            third_stays = third and not third_scores
            r = int(third_scores)
            nb = 0
            if third_stays:
                nb |= 4
            if second:
                nb |= 2 if third_stays else 4     # 3루가 막혀 있으면 2루 주자는 그대로
            if first:
                nb |= 2
            add(pr, o + 1, nb & 7, r)
    else:
        add(P["GO"], 3, 0, 0)
    # 뜬공
    if o < 2 and third:
        add(P["FO"] * SF_RATE, o + 1, b & ~4, 1)
        add(P["FO"] * (1 - SF_RATE), o + 1, b, 0)
    else:
        add(P["FO"], o + 1, b, 0)
    return out


TR = {(o, b): transitions(o, b) for o in range(3) for b in range(8)}
for k, v in TR.items():
    assert abs(sum(x[0] for x in v) - 1) < 1e-9, (k, sum(x[0] for x in v))


# ---- 반 이닝 득점 분포 ------------------------------------------------------
def run_dists():
    f = np.zeros((3, 8, RMAX + 1))
    f[:, :, 0] = 1.0
    for _ in range(80):
        g = np.zeros_like(f)
        for (o, b), tr in TR.items():
            for p, no, nb, r in tr:
                if no >= 3:
                    g[o, b, min(r, RMAX)] += p
                else:
                    src = f[no, nb]
                    if r == 0:
                        g[o, b] += p * src
                    else:
                        sh = np.zeros(RMAX + 1)
                        sh[r:] = src[: RMAX + 1 - r]
                        sh[RMAX] += src[RMAX + 1 - r:].sum()
                        g[o, b] += p * sh
        if np.abs(g - f).max() < 1e-12:
            f = g
            break
        f = g
    return f


F = run_dists()
F0 = F[0, 0]   # 반 이닝 시작(무사 주자 없음)

# ---- 승리확률 ---------------------------------------------------------------
NI = MAX_INN + 1
SZ = 2 * D + 1
clampi = lambda x: np.clip(x, -D, D) + D
Rs = np.arange(RMAX + 1)
Hs = np.zeros((NI + 2, 2, SZ))     # 반 이닝 시작 시점 홈 승리확률 [이닝][초0/말1][d+D]
dvec = np.arange(-D, D + 1)


def tie_val(d):
    return np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))


def start_vec(i, half):
    """반 이닝 시작 시점 승리확률 벡터(d 별)"""
    if i > MAX_INN:
        return tie_val(dvec)
    v = Hs[i][half].copy()
    if half == 1 and i >= 9:
        v = np.where(dvec > 0, 1.0, v)
    return v


def after_half_vec(i, half):
    """반 이닝이 끝난 직후(종료 시 d 별) 다음 반 시작 값"""
    if half == 0:
        return start_vec(i, 1)
    nxt = start_vec(i + 1, 0)
    if i >= 9:
        return np.where(dvec > 0, 1.0, np.where(dvec < 0, 0.0, nxt))
    return nxt


for i in range(MAX_INN, 0, -1):
    ah = after_half_vec(i, 1)
    Hs[i][1] = [F0 @ ah[clampi(d + Rs)] for d in dvec]
    ah = after_half_vec(i, 0)
    Hs[i][0] = [F0 @ ah[clampi(d - Rs)] for d in dvec]

AH = {(i, h): after_half_vec(i, h) for i in range(1, MAX_INN + 1) for h in (0, 1)}
# Vt[i][half][o][b][d+D]: 타석 진행 중 상태의 홈 승리확률
Vt = np.zeros((NI + 1, 2, 3, 8, SZ))
for i in range(1, MAX_INN + 1):
    for half in (0, 1):
        ah = AH[(i, half)]
        sgn = 1 if half == 1 else -1
        for o in range(3):
            for b in range(8):
                v = np.array([F[o, b] @ ah[clampi(d + sgn * Rs)] for d in dvec])
                if half == 1 and i >= 9:
                    v = np.where(dvec > 0, 1.0, v)
                Vt[i][half][o][b] = v


def li_raw(i, half, o, b, d):
    di = int(np.clip(d, -D, D)) + D
    v0 = Vt[i][half][o][b][di]
    sgn = 1 if half == 1 else -1
    ah = AH[(i, half)]
    tot = 0.0
    for p, no, nb, r in TR[(o, b)]:
        ni = int(np.clip(d + sgn * r, -D, D)) + D
        v1 = ah[ni] if no >= 3 else Vt[i][half][no][nb][ni]
        tot += p * abs(v1 - v0)
    return tot


# ---- 상태 도달 확률 (평균 1.0 정규화·경계값 계산용) --------------------------------
KEYS = sorted(((o, rs, b) for o in range(3) for rs in range(RMAX + 1) for b in range(8)), key=lambda k: (k[0], k[1] * 10 + pop(k[2])))


def reach_weights():
    W = {}
    start = {0: 1.0}          # 1회 초 시작: 점수차 0
    for i in range(1, MAX_INN + 1):
        for half in (0, 1):
            nxt_start = {}
            for d0, pm in start.items():
                if pm < 1e-13:
                    continue
                if half == 1 and i >= 9 and d0 > 0:
                    continue   # 말 공격 없이 종료
                pend = np.zeros((3, RMAX + 1, 8))
                pend[0, 0, 0] = pm
                for o, rs, b in KEYS:
                    p = pend[o, rs, b]
                    if p < 1e-14:
                        continue
                    d = d0 + (rs if half == 1 else -rs)
                    if half == 1 and i >= 9 and d > 0:
                        continue   # 끝내기
                    key = (i, half, o, b, int(np.clip(d, -D, D)))
                    W[key] = W.get(key, 0) + p
                    for q, no, nb, r in TR[(o, b)]:
                        nrs = min(rs + r, RMAX)
                        if no >= 3:
                            nd = d0 + (nrs if half == 1 else -nrs)
                            nxt_start[nd] = nxt_start.get(nd, 0) + p * q
                        else:
                            pend[no, nrs, nb] += p * q
            new = {}
            for d, pm in nxt_start.items():
                if half == 1 and i >= 9 and d != 0:
                    continue   # 정규 이닝이 끝나면 동점일 때만 연장
                new[d] = new.get(d, 0) + pm
            start = new
    return W


W = reach_weights()
total_w = sum(W.values())
raw = {k: li_raw(*k) for k in W}
mean_raw = sum(W[k] * raw[k] for k in W) / total_w
print(f"상태 {len(W)}개, 평균 |ΔWE| = {mean_raw:.4f} (이 값이 LI 1.0)")


# ---- 표 ----------------------------------------------------------------------
table = []
for i in range(1, MAX_INN + 1):
    halves = []
    for half in (0, 1):
        outs = []
        for o in range(3):
            bs = []
            for b in range(8):
                bs.append([round(li_raw(i, half, o, b, d) / mean_raw, 3) for d in range(-D, D + 1)])
            outs.append(bs)
        halves.append(outs)
    table.append(halves)


# ---- 기존 점수 단계와 발동 빈도를 맞추는 경계값 -----------------------------------------
def old_score(i, o, b, d):
    s = 0
    if i >= 9:
        s += 3
    elif i >= 7:
        s += 2
    elif i >= 5:
        s += 1
    diff = abs(d)
    if i >= 3:
        s += 3 if diff <= 1 else 2 if diff <= 2 else 1 if diff <= 4 else 0
    s += 2 - o
    s += (1 if b & 1 else 0) + (2 if b & 2 else 0) + (3 if b & 4 else 0)
    return s


items = sorted(((raw[k] / mean_raw, W[k], old_score(k[0], k[2], k[3], k[4])) for k in W), key=lambda x: -x[0])
anchors = []
for score in (3, 6, 8, 10, 13):
    if score in FIXED_ANCHORS:
        cut = FIXED_ANCHORS[score]
        share = sum(w for li, w, _ in items if li >= cut) / total_w
        anchors.append([cut, score])
        print(f"점수 {score:>2} 이상 {share*100:5.1f}% → LI {cut:.2f} 이상 (직접 지정)")
        continue
    share = sum(w for _, w, s in items if s >= score) / total_w
    cum = 0.0
    cut = items[-1][0]
    for li, w, _ in items:
        cum += w / total_w
        if cum >= share:
            cut = li
            break
    anchors.append([round(cut, 3), score])
    print(f"점수 {score:>2} 이상 {share*100:5.1f}% → LI {cut:.2f} 이상")

out = {
    "inningMax": MAX_INN, "diffMax": D,
    "note": "li[이닝-1][초0/말1][아웃][주자비트(1루=1,2루=2,3루=4)][점수차(홈-원정)+diffMax]",
    "anchors": anchors,
    "li": table,
}
with open(OUT_PATH, "w") as fp:
    json.dump(out, fp, separators=(",", ":"))
print("저장:", os.path.abspath(OUT_PATH), f"({os.path.getsize(OUT_PATH)/1024:.0f} KB)")
