"""
백테스트용 상황 중요도 조회 (앱의 src/leverage.js 와 같은 방식)
------------------------------------------------------------
../src/data/leverage.json (23_leverage_table.py 가 만든 LI 표)을 읽어, 앱과 같은 '환산 점수'를 돌려준다.
기존 임계값(lev >= 8, 10 …)을 그대로 쓸 수 있다.

    LEV_MODE=li  (기본)  LI 표 기준
    LEV_MODE=old         예전 합산 점수 기준 (이전 백테스트 결과를 다시 재현할 때)
"""
import json
import os

MODE = os.environ.get("LEV_MODE", "li").lower()
_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "data", "leverage.json")
_T = None


def _table():
    global _T
    if _T is None:
        with open(_PATH) as fp:
            _T = json.load(fp)
    return _T


def li_to_score(li, anchors):
    pts = [[0.0, 0.0]] + [list(a) for a in anchors]
    if li <= 0:
        return 0.0
    for i in range(1, len(pts)):
        if li <= pts[i][0]:
            (x0, y0), (x1, y1) = pts[i - 1], pts[i]
            return y0 + (y1 - y0) * (li - x0) / (x1 - x0)
    (x0, y0), (x1, y1) = pts[-2], pts[-1]
    return y1 + (y1 - y0) * (li - x1) / (x1 - x0)


def lev_score(inning, away_bats, outs, b1, b2, b3, home_diff):
    """away_bats: 초(원정 공격)면 True. home_diff: 홈 − 원정 점수. 반환: 앱과 같은 환산 점수"""
    t = _table()
    D = t["diffMax"]
    inn = int(min(max(inning, 1), t["inningMax"]))
    half = 0 if away_bats else 1
    bases = (1 if b1 else 0) | (2 if b2 else 0) | (4 if b3 else 0)
    d = int(max(-D, min(D, round(home_diff))))
    o = int(min(max(outs, 0), 2))
    li = t["li"][inn - 1][half][o][bases][d + D]
    return max(0.0, li_to_score(li, t["anchors"]))


def is_top(topbot):
    """Statcast inning_topbot ('Top'/'Bot') → 초이면 True"""
    return str(topbot).lower().startswith("t")
