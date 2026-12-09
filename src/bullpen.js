// 불펜 가용성: 사용자가 입력한 "연속 등판 일수"로 가용 / 주의 / 휴식 권장을 판정합니다.
// consec = 오늘 경기 직전까지 연속으로 등판한 날 수 (어제만 던졌으면 1, 어제·그제 던졌으면 2).
// 판정 기준(RULE)은 야구계 통상의 경험칙입니다. 리그 데이터(REST_EFFECTS)로 확인된 근거는 두 가지입니다.
//  1) 연투 구간별 성적 차이(뚜렷한 것만 표시) — 4시즌 합산 결과 연투로 성적이 떨어진다는 증거는 없음
//  2) 그 구간의 실제 등판 빈도(share) — 3일 이상 연속 등판은 구원 타석의 0.008%뿐이라 감독이 거의 쓰지 않는 구간.
//     "휴식 권장"을 교체 후보에서 빼는 근거는 성적 저하가 아니라 이 빈도다.

const RULE = {
  restConsec: 3,      // 이 일수 이상 연속 등판했으면 휴식 권장
  cautionConsec: 2,   // 이 일수 연속 등판했으면 주의
};
export const MAX_CONSEC = 4;   // 입력 상한 (4일 이상은 표본이 거의 없음)

export function bullpenStatus(effects, consec) {
  const c = Math.max(0, Math.min(MAX_CONSEC, Math.floor(Number(consec) || 0)));
  let level = "ok";
  if (c >= RULE.restConsec) level = "rest";
  else if (c >= RULE.cautionConsec) level = "caution";
  const label = { ok: "가용", caution: "주의", rest: "휴식 권장" }[level];
  // 이 구간에서 측정된 리그 평균 영향 (표준오차의 2배를 넘는 뚜렷한 것만 근거로 표시)
  const e = effects?.consec?.[c >= 3 ? "3+" : String(c)];
  const total = Object.values(effects?.consec || {}).reduce((a, x) => a + (x?.n || 0), 0);
  const share = e && total ? e.n / total : null;   // 이 구간 등판이 전체 구원 타석에서 차지하는 비율
  const eff = e && Math.abs(e.dx) > 2 * e.se ? [{ name: `${c}일 연속 등판`, dx: e.dx, dv: e.dv }] : [];
  const text = c ? `${c}일 연속 등판` : "연투 아님";
  return { level, label, consec: c, text, eff, share };
}
