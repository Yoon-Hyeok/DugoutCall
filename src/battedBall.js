// 타구 속도 × 발사각 산점도용 계산 (그리기는 App.jsx 의 BattedBallChart)
export const HARD_HIT_MPH = 95;
export const SWEET_SPOT = [8, 32];   // 스윗스팟 발사각 범위(도)

// BARREL_ZONE {정수 mph: [최소 발사각, 최대 발사각]} -> [{v, lo, hi}] (속도 오름차순, 각 구간은 [v, v+1) mph).
// 배럴 영역은 속도가 오를수록 넓어지므로(위 끝은 커지고 아래 끝은 작아짐) 데이터가 그 규칙을 처음 어기는 속도(표본이 적은 고속 구간)부터는
// 직전 구간에서 위는 1.5°/mph, 아래는 1°/mph 씩 넓히되 위 50°·아래 8°에서 멈추는 근사로 이어 그린다.
const BARREL_EDGE = { hiMax: 50, loMin: 8, hiStep: 1.5, loStep: 1, vMax: 120 };
export function barrelBands(zone) {
  const rows = Object.entries(zone || {}).map(([v, [lo, hi]]) => ({ v: Number(v), lo, hi })).sort((a, b) => a.v - b.v);
  const out = [];
  for (const r of rows) {
    const q = out[out.length - 1];
    if (q && (r.hi < q.hi || r.lo > q.lo)) break;   // 규칙을 어긴 구간부터는 근사로 대체
    out.push(r);
  }
  if (!out.length) return out;
  const { hiMax, loMin, hiStep, loStep, vMax } = BARREL_EDGE;
  for (let q = out[out.length - 1], v = q.v + 1; v < vMax; v++) {
    q = { v, lo: Math.max(loMin, q.lo - loStep), hi: Math.min(hiMax, q.hi + hiStep) };
    out.push(q);
  }
  return out;
}

// 표본 p = [속도×10, 발사각×10, 배럴(0/1), …] -> 점 목록(배럴은 맨 뒤에 와서 위에 그려짐)과 구분별 개수
export function batted(p) {
  const pts = [];
  for (let i = 0; i + 2 < p.length; i += 3) {
    const ev = p[i] / 10, la = p[i + 1] / 10, brl = p[i + 2] === 1;
    pts.push({ ev, la, kind: brl ? "barrel" : ev >= HARD_HIT_MPH ? "hard" : "other" });
  }
  const order = { other: 0, hard: 1, barrel: 2 };
  pts.sort((a, b) => order[a.kind] - order[b.kind]);
  const count = { barrel: 0, hard: 0, other: 0 };
  for (const q of pts) count[q.kind]++;
  return { pts, count };
}
