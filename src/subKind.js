// 실제 교체의 종류 분류와 앱 검토 종류 (교체 비교 화면용)
export const SUB_KINDS = [["pitch", "투수 교체"], ["pinch", "대타"], ["run", "대주자"], ["field", "대수비"]];
export const SUB_KIND_NAME = { pitch: "투수 교체", pinch: "대타", run: "대주자", field: "대수비", other: "기타 교체" };

// 라인업이 바뀐 것을 감지한 시점의 상태로 타자 쪽 교체의 종류를 추정한다.
//  · 우리 팀 공격 중이고 새 선수가 지금 타석의 타자면 대타, 베이스 위에 있으면 대주자
//  · 우리 팀 수비 중이거나, 공격 중이라도 수비 위치만 바뀐 경우는 대수비
//  · 그 밖에는 기타 (감지가 늦어 상태가 바뀐 경우 등)
export function classifySub({ weBat, newId, batterId, runnerIds = [], oldPos, newPos }) {
  if (!weBat) return "field";
  if (newId != null && newId === batterId) return "pinch";
  if (newId != null && runnerIds.includes(newId)) return "run";
  if (oldPos && newPos && oldPos !== newPos) return "field";
  return "other";
}

// 실제 교체 기록 하나의 종류 (투수는 slotIndex -1)
export const subKindOf = (a) => (a.slotIndex === -1 ? "pitch" : a.subKind || "other");

// 반 이닝 번호 (초 = 짝수, 말 = 홀수). 우리 팀 공격·수비 이닝은 번갈아 오므로 2 차이 = 1이닝
export const halfIdx = (inning, half) => inning * 2 + (half === "bottom" ? 1 : 0);

export function compareReview(episodes, actualSubs) {
  const used = new Set();
  const rows = [];
  episodes.forEach((e) => {
    // 같은 선수를 같은 종류로 실제로 바꾼 교체가 "검토를 시작한 그 타석"(그때 끝난 타석 수 paDone 이 같음) 안에, 검토 시작 이후에 있으면 일치. 종류: 투수·대타·대주자·대수비
    const hit = actualSubs.find((a, i) => !used.has(i) && subKindOf(a) === e.kind && a.outName === e.curName
      && a.sig >= e.startSig && e.paDone != null && a.paDone === e.paDone) || null;
    if (hit) used.add(actualSubs.indexOf(hit));
    rows.push({ type: "app", ep: e, hit, sig: e.startSig, kind: e.kind });
  });
  actualSubs.forEach((a, i) => { if (!used.has(i)) rows.push({ type: "actual", act: a, sig: a.sig ?? 0, kind: subKindOf(a) }); });
  rows.sort((a, b) => (a.sig ?? 0) - (b.sig ?? 0));
  return rows;
}

// 공격/수비 모드가 지금 이닝 초/말과 맞는지: 초는 원정팀 공격, 말은 홈팀 공격. 이닝이 바뀐 직후 모드가 늦게 따라오는 순간을 걸러내는 데 쓴다
export const modeMatchesHalf = (mode, half, weAreHome) => (mode === "offense") === (half === "bottom" ? weAreHome : !weAreHome);

// 검토 구간 기록: 같은 이닝·초말에 같은 항목(kind+key)을 다시 검토하면 새 줄을 만들지 않고 기존 구간을 다시 연다.
// (리플레이를 앞뒤로 오가거나 판단이 잠깐 꺼졌다 켜져도 한 번만 기록되도록)
export function openOrReuse(log, ep) {
  const i = log.findIndex(e => e.kind === ep.kind && e.key === ep.key && e.inning === ep.inning && e.half === ep.half && (ep.kind !== "pinch" || e.pa === ep.pa));   // 대타는 같은 타자의 다른 타석(그 이닝 타석 수가 다름)이면 별개 구간
  if (i < 0) return [...log, ep];
  const e = log[i];
  const out = log.slice();
  out[i] = { ...e, open: true, bestName: ep.bestName, lastInning: ep.lastInning, lastHalf: ep.lastHalf,
    startSig: Math.min(e.startSig, ep.startSig), lastSig: Math.max(e.lastSig, ep.lastSig) };
  return out;
}

// 검토를 시작한 시점의 타석 결과: 그때 이미 끝난 타석 수(paDone) 다음부터 같은 타자의 첫 완료 타석. 아직 끝나지 않았거나 못 찾으면 null
export function resultOfEpisode(plays, ep) {
  if (!ep || ep.batterId == null || ep.paDone == null || !Array.isArray(plays)) return null;
  return plays.slice(ep.paDone).find(p => p.batterId === ep.batterId) || null;
}
