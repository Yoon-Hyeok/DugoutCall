// 상황 중요도: 이닝·초/말·아웃·주자·점수차 조합의 Leverage Index(LI) 표를 조회하고,
// 앱의 기존 점수 단계(3·6·8·10·13)에 맞는 값으로 환산한다.
// 표 생성: data-pipeline/23_leverage_table.py (LI 1.0 = 평균 상황)
//
// 환산: 표에 저장된 경계값(anchors: 3점은 옛 점수와 같은 비율, 6·8·10·13점은 LI 0.85·2.0·2.5·4.0 지정)을 따라 선형 보간.
//   → 추천·대타·투수교체 임계값(점수 기준)은 그대로 두고 점수만 환산해 사용.
// 표시 단계 (환산 점수 기준)
//   매우 높음 ≥13점(LI 4.0 이상, 상위 약 1.4%) · 높음 ≥8점(LI 2.0 이상 = 일반적인 High, 상위 약 11%)
//   · 보통 ≥6점(LI 0.85 이상 = 일반적인 Medium) · 낮음 ≥3점(LI 0.39 이상) · 매우 낮음
// 검토·추천 기준: 투수교체·대타 검토 8점(높음 이상), 대주자·대수비 '추천' 10점(LI 2.5)
const LEVELS = [
  [13, "매우 높음", "var(--bad)", 5],
  [8, "높음", "var(--accent)", 4],
  [6, "보통", "var(--neutral)", 3],
  [3, "낮음", "var(--text-faint)", 2],
  [-Infinity, "매우 낮음", "var(--text-faint)", 1],
];

// LI → 환산 점수 (경계값 사이는 직선, 양 끝은 기울기를 이어서 연장)
export function liToScore(li, anchors) {
  const pts = [[0, 0], ...anchors];
  if (li <= 0) return 0;
  for (let i = 1; i < pts.length; i++) {
    if (li <= pts[i][0]) {
      const [x0, y0] = pts[i - 1], [x1, y1] = pts[i];
      return y0 + (y1 - y0) * (li - x0) / (x1 - x0);
    }
  }
  const [x0, y0] = pts[pts.length - 2], [x1, y1] = pts[pts.length - 1];
  return y1 + (y1 - y0) * (li - x1) / (x1 - x0);
}

// 홈 − 원정 점수차: 우리 팀이 홈인지는 (공격 중인가) === (말인가) 로 알 수 있음
export function homeDiff(sit, mode) {
  const weAreHome = (mode === "offense") === (sit.half === "bottom");
  return weAreHome ? sit.scoreUs - sit.scoreThem : sit.scoreThem - sit.scoreUs;
}

export function leverageIndex(table, sit, mode) {
  const inn = Math.min(Math.max(sit.inning || 1, 1), table.inningMax);
  const half = sit.half === "bottom" ? 1 : 0;
  const bases = (sit.first ? 1 : 0) | (sit.second ? 2 : 0) | (sit.third ? 4 : 0);
  const D = table.diffMax;
  const d = Math.max(-D, Math.min(D, homeDiff(sit, mode)));
  const outs = Math.min(Math.max(sit.outs || 0, 0), 2);
  return table.li[inn - 1][half][outs][bases][d + D];
}

export function leverageOf(table, sit, mode) {
  const li = leverageIndex(table, sit, mode);
  const score = Math.max(0, liToScore(li, table.anchors));
  const [, level, color, rank] = LEVELS.find(([min]) => score >= min);
  return { level, score, li, color, rank };
}
