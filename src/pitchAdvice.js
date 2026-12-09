// 볼카운트·주자 상황에 맞는 구종/코스 추천 (순수 함수 모음 — React/데이터 import 없이 인자로 받아서 테스트하기 쉽게 만듦)
//
// 핵심 아이디어
//  1) 투수가 이 카운트에서 던질 구종 비율을 예측한다 (투수의 카운트별 실제 비율을, 표본이 적으면 "투수 레퍼토리 × 리그 카운트 경향"으로 보정)
//  2) 구종마다 '투구 1개당 기대 가치'를 계산한다 (타자·투수·리그 카운트 기준을 곱하는 방식, 기존 스플릿 계산과 같은 형태)
//       V = 투구당 기대 피해 (주자·아웃 상황 보정은 62번 검증에서 효과가 없어 제외)
//  3) 공격 모드: 투수가 던질 확률 × (V 가 평균보다 높은 정도) 순으로 "노릴 공", 확률이 높은데 V 가 낮으면 "참을 공"
//     수비 모드: 우리 투수의 레퍼토리 중 V 가 낮은(타자에게 불리한) 순으로 "던질 공"
//  4) 코스: Statcast 에는 '목표 위치'가 없어서, 그 투수가 그 구종을 평소 지나가는 존 분포 × 타자의 존별 타구 질로 순위를 매긴 참고 정보
// 모든 숫자는 '기대값 기준 참고'이며 포수 사인·컨디션·경기 흐름은 반영하지 않는다.

export const BUCKET_LABEL = {
  start: "0-0", ahead: "투수 유리", even: "균형", behind: "타자 유리", three_ball: "3볼", two_strike: "2스트라이크", full: "풀카운트",
};

// data-pipeline/pitch_utils.py 의 add_pitch_flags 가 만드는 bucket 과 반드시 같은 정의
export function countBucket(balls, strikes) {
  if (balls === 0 && strikes === 0) return "start";
  if (balls === 3 && strikes === 2) return "full";
  if (strikes === 2) return "two_strike";
  if (balls === 3) return "three_ball";
  if (strikes > balls) return "ahead";
  if (strikes === balls) return "even";
  return "behind";
}

// ---- 튜닝 상수 (표본이 작을수록 리그/레퍼토리 쪽으로 당기는 강도: 단위 = 투구 수)
const SHRINK_MIX = 60;
const SHRINK_METRIC = { dmg: 250, whiff: 120, gb: 150, air: 150, k: 600, bip: 150, swing: 120 };   // k: 39번 백테스트에서 K=600~1200이 최소(150일 때 효과 과대반영)
const TODAY_K = 10;               // 오늘 투구 구종 비율을 평소 비율 쪽으로 당기는 강도(투구 수). 40번 백테스트: K=10~15 최소, 배수 상한은 두지 않는 쪽이 로그손실 최소
const MIN_USAGE_FOR_PICK = 0.03;     // 예상 비율이 3% 미만인 구종은 추천 후보에서 제외
const MIN_ZONE_USAGE = 0.06;         // 코스 추천은 그 구종이 평소 6% 이상 지나가는 존만

const METRICS = ["dmg", "whiff", "gb", "air", "k", "bip", "swing"];
const sum = (arr) => arr.reduce((a, b) => a + b, 0);

// 지표 하나를 표본 크기에 맞게 리그 기준 쪽으로 당긴 뒤 '리그 대비 비율'로 반환
function shrunkRatio(entity, lgAll, m) {
  if (!lgAll || !lgAll[m]) return 1;
  if (!entity || entity.n == null) return 1;
  const k = SHRINK_METRIC[m] ?? 150;
  const v = (entity.n * entity[m] + k * lgAll[m]) / (entity.n + k);
  return v / lgAll[m];
}

// ---- 1) 예상 구종 비율
export function predictMix(data, pitcherId, side, bucket, today = null) {
  const arsenal = data.PITCHER_ARSENAL?.[pitcherId] || {};
  const lgB = data.LEAGUE_PITCH_METRICS?.[bucket] || {};
  const lgAll = data.LEAGUE_PITCH_METRICS?.all || {};
  const share = (tbl) => {
    const tot = sum(Object.values(tbl).map((o) => o.n || 0));
    const r = {}; Object.entries(tbl).forEach(([k, o]) => { r[k] = tot ? (o.n || 0) / tot : 0; });
    return r;
  };
  const sB = share(lgB), sA = share(lgAll);
  // 투수 레퍼토리에 리그의 '이 카운트 쏠림'을 곱한 사전 분포
  let prior = {};
  Object.entries(arsenal).forEach(([k, a]) => {
    const tilt = sA[k] > 0 && sB[k] != null ? sB[k] / sA[k] : 1;
    prior[k] = a * (tilt || 1);
  });
  let tot = sum(Object.values(prior));
  Object.keys(prior).forEach((k) => { prior[k] = tot ? prior[k] / tot : 0; });
  const cell = data.PITCHER_COUNT_MIX?.[pitcherId]?.[side]?.[bucket];
  const n = cell?.n ?? 0;
  const mix = {};
  const keys = new Set([...Object.keys(prior), ...Object.keys(cell?.mix || {})]);
  keys.forEach((k) => { mix[k] = (n * (cell?.mix?.[k] ?? 0) + SHRINK_MIX * (prior[k] ?? 0)) / (n + SHRINK_MIX); });
  tot = sum(Object.values(mix));
  Object.keys(mix).forEach((k) => { mix[k] = tot ? mix[k] / tot : 0; });
  // 오늘 이 경기에서 던진 구종 비율이 평소 레퍼토리와 다르면 그만큼 기울임 (TODAY_K구를 평소 비율로 깔고 오늘 투구를 더해 수축)
  let todayN = 0;
  if (today) {
    const aTot = sum(Object.values(arsenal));
    todayN = sum(Object.keys(arsenal).map((k) => today[k] || 0));
    if (todayN > 0 && aTot > 0) {
      Object.keys(mix).forEach((k) => {
        const a = (arsenal[k] || 0) / aTot;
        if (a > 0) mix[k] *= ((today[k] || 0) + TODAY_K * a) / (todayN + TODAY_K) / a;   // 배수 상한 없음(0.5~2 상한은 40번에서 −66‰ → 상한 없음 −99‰)
      });
      tot = sum(Object.values(mix));
      Object.keys(mix).forEach((k) => { mix[k] = tot ? mix[k] / tot : 0; });
    }
  }
  return { mix, n, usedCell: n > 0, arsenal, todayN };
}

// ---- 2) 구종·카운트·상황별 투구당 기대 가치 (타자 팀 기준: 클수록 타자에게 유리)

export function pitchValue(data, { batterId, pitcherId, type, bucket, sit }) {
  const lgAll = data.LEAGUE_PITCH_METRICS?.all?.[type];
  const lgB = data.LEAGUE_PITCH_METRICS?.[bucket]?.[type] || lgAll;
  if (!lgAll || !lgB) return null;
  const B = data.BATTER_PITCH_METRICS?.[batterId]?.[type];
  const P = data.PITCHER_PITCH_METRICS?.[pitcherId]?.[type];
  const m = {};
  METRICS.forEach((k) => { m[k] = (lgB[k] ?? lgAll[k] ?? 0) * shrunkRatio(B, lgAll, k) * shrunkRatio(P, lgAll, k); });
  // 상황(주자·아웃) 보정과 2스트라이크 파울 가치는 62번 검증에서 효과가 없어 쓰지 않는다.
  // 스윙당 가치: 결과가 난 스윙(헛스윙·인플레이)만 분모로 쓴다 (헛스윙은 0이라 위험이 반영됨).
  const value = m.dmg;
  const decisive = (m.whiff ?? 0) + (m.bip ?? 0);
  const swingValue = value / Math.max(decisive, 0.03), swingBase = decisive;
  // 근거 표시용: 타자·투수가 이 구종에서 리그 평균 대비 어떤지 (1.0 = 평균, 표본 수축 적용)
  const why = { bDmg: shrunkRatio(B, lgAll, "dmg"), pDmg: shrunkRatio(P, lgAll, "dmg"), bWhiff: shrunkRatio(B, lgAll, "whiff"), pWhiff: shrunkRatio(P, lgAll, "whiff"),
    cnt: lgAll.dmg > 0 ? (lgB.dmg ?? lgAll.dmg) / lgAll.dmg : 1 };   // cnt: 이 카운트 구간의 구종 기본 피해 / 전체 평균
  return { value, swingValue, swing: swingBase, why, base: value, whiff: m.whiff, gb: m.gb, air: m.air, k: m.k, nBatter: B?.n ?? 0, nPitcher: P?.n ?? 0 };
}

// ---- 3) 코스: 존 번호 → 라벨. 몸쪽/바깥쪽이 헷갈려서 포수 시점의 좌측/우측으로 표시 (타자 손과 무관)
export function zoneLabel(zone, side) {
  const z = Number(zone);
  const col = (c) => (c === 0 ? "좌측" : c === 1 ? "가운데" : "우측");
  if (z >= 1 && z <= 9) {
    const row = Math.floor((z - 1) / 3), c = (z - 1) % 3;
    return `${["높은", "중간", "낮은"][row]} ${col(c)}`;
  }
  const map = { 11: ["높은", 0], 12: ["높은", 2], 13: ["낮은", 0], 14: ["낮은", 2] };
  const [r, c] = map[z] || ["", 1];
  return `존 밖 ${r} ${col(c)}`;
}

export function zoneAdvice(data, { mode, batterId, pitcherId, type, side }) {
  const usage = data.PITCHER_PITCH_ZONE?.[pitcherId]?.[type];
  const bz = data.BATTER_ZONE?.[batterId];
  if (!usage) return [];
  const bOverall = data.BATTER_PROFILE2?.[batterId]?.xwobaOverall;
  const rows = [];
  Object.entries(usage).forEach(([zone, u]) => {
    if (u < MIN_ZONE_USAGE) return;
    if (Number(zone) > 9) return;   // 존 밖(11~14)은 항상 제외: 타구 질은 낮아 보이지만 볼 비용이 커서 실제로는 불리(60번: 존 밖 포함 +0.026 vs 존 안만 -0.014)
    const xw = bz?.[zone];
    // 타자 존별 타구 질: 표본이 얇으니 타자 전체 xwOBA 쪽으로 반쯤 당김
    const adj = xw != null && bOverall != null ? 0.5 * xw + 0.5 * bOverall : (bOverall ?? null);
    rows.push({ zone, label: zoneLabel(zone, side), usage: u, batterXw: adj, known: xw != null });
  });
  if (!rows.length) return [];
  const ref = bOverall ?? 0.32;
  // 수비: 타자가 약한 존 먼저 / 공격: 투수가 자주 오는데 타자가 강한 존 먼저
  // 순위는 존별 리그 평균 타구 질로 정한다. 타자 개인 존 값을 섞으면 순위가 나빠졌다(58·59번: 수비 -0.017 vs -0.033, 공격 +0.004 vs +0.069).
  // 리그 값이 없으면 예전 방식(타자 존 값, 공격은 투수 비율 곱)으로 대신한다.
  const lg = data.LEAGUE_ZONE;
  const useLg = lg && rows.every((r) => lg[r.zone] != null);
  rows.forEach((r) => { r.leagueXw = useLg ? lg[r.zone] : null; });
  rows.sort((a, b) => {
    if (useLg) return mode === "defense" ? a.leagueXw - b.leagueXw : b.leagueXw - a.leagueXw;
    const sa = (a.batterXw ?? ref), sb = (b.batterXw ?? ref);
    return mode === "defense" ? sa - sb : sb * b.usage - sa * a.usage;
  });
  return rows.slice(0, 3);
}

// ---- 4) 추천 본체
export function recommend(data, args) {
  const { mode, balls = 0, strikes = 0, sit = {}, side = "R", batterId, pitcherId, todayMix = null } = args;
  const bucket = countBucket(balls, strikes);
  if (!batterId || !pitcherId) return { ok: false, reason: "타자와 투수를 모두 지정해야 합니다." };
  if (!data.LEAGUE_PITCH_METRICS?.all || !Object.keys(data.LEAGUE_PITCH_METRICS.all).length) {
    return { ok: false, reason: "추천에 필요한 데이터가 아직 없습니다 (data-pipeline 15·16·17번 실행 후 24번 --write)." };
  }
  const { mix, n, usedCell, arsenal, todayN } = predictMix(data, pitcherId, side, bucket, todayMix);
  const types = Object.keys(mix).filter((k) => mix[k] > 0);
  const rows = types.map((type) => {
    const v = pitchValue(data, { batterId, pitcherId, type, bucket, sit });
    return v ? { type, usual: arsenal[type] ?? 0, p: mix[type], ...v } : null;
  }).filter(Boolean);
  if (!rows.length) return { ok: false, reason: "이 투수의 구종 데이터가 부족합니다." };
  const ptot = sum(rows.map((r) => r.p));            // 가치 계산이 안 되는 구종을 뺐으므로 다시 합이 1이 되게 맞춤
  rows.forEach((r) => { r.p = r.p / ptot; });
  if (todayN > 0) {   // 오늘 투구를 반영하기 전(평소) 비율 — 화면에서 변화량을 보여주는 용도
    const base = predictMix(data, pitcherId, side, bucket).mix;
    const btot = sum(rows.map((r) => base[r.type] || 0)) || 1;
    rows.forEach((r) => { r.p0 = (base[r.type] || 0) / btot; });
  }
  // 공격: 스윙당 가치 기준 (스윙이 많이 오는 구종에 가중) / 수비: 투구당 가치 기준
  const swingMode = mode === "offense";
  const val = (r) => (swingMode ? r.swingValue : r.value);
  const wt = (r) => (swingMode ? r.p * r.swing : r.p);
  const vbar = sum(rows.map((r) => wt(r) * val(r))) / (sum(rows.map(wt)) || 1);
  rows.forEach((r) => { r.edge = val(r) - vbar; r.index = vbar > 0.01 ? Math.round((val(r) / vbar) * 100) : null; });
  const candidates = rows.filter((r) => r.p >= MIN_USAGE_FOR_PICK);
  const out = { ok: true, mode, bucket, bucketLabel: BUCKET_LABEL[bucket], mixSample: Math.round(n), usedCell, todayN, rows: rows.sort((a, b) => b.p - a.p), vbar };
  if (mode === "offense") {
    out.look = [...candidates].filter((r) => r.edge > 0).sort((a, b) => b.p * b.edge - a.p * a.edge).slice(0, 2);
    out.avoid = [...candidates].filter((r) => r.edge < 0).sort((a, b) => a.p * a.edge - b.p * b.edge).slice(0, 2);
  } else {
    out.throw = [...candidates].sort((a, b) => a.value - b.value).slice(0, 3);
    out.avoid = [...candidates].sort((a, b) => b.value - a.value).slice(0, 1);
  }
  // 코스: 공격은 '칠 만한 구종' 전부, 수비는 가장 좋은 던질 구종 하나 (구종마다 상위 3곳)
  const focus = mode === "offense" ? out.look : out.throw.slice(0, 1);
  out.zones = focus.flatMap((f) => zoneAdvice(data, { mode, batterId, pitcherId, type: f.type, side }).map((z) => ({ ...z, type: f.type })));
  return out;
}
