// 실시간·리플레이 동기화에서 로스터(벤치·제외 명단·투구수)를 갱신하는 순수 함수들.
// 리플레이를 뒤로 돌리면 앞에서 일어난 교체가 취소돼야 하므로, 앞으로 갈 때의 갱신을 거꾸로도 처리한다.

// 라인업 교체: left = 라인업에서 나가는 선수, entered = 들어오는 선수. taken = 벤치에서 라인업으로 들어가며 벤치에서 빠진 선수 {id: 선수}
// 앞으로: 들어온 선수는 벤치에서 빠진다. 뒤로: 나가는 선수(원래 벤치에 있던 선수)는 벤치로 돌아온다.
export function benchAfter(bench, taken, { left = [], entered = [], backward = false }) {
  let out = bench.filter((p) => !entered.some((e) => e.id === p.id));
  if (backward) for (const p of left) { const orig = taken[p.id]; if (orig && !out.some((x) => x.id === p.id)) out = [...out, orig]; }
  return out;
}

// 제외 명단(교체돼 나간 선수): 앞으로는 나간 선수를 넣고, 뒤로는 벤치로 돌아가는 선수는 넣지 않으며 라인업에 되돌아오는 선수는 뺀다
export function removedAfter(removed, taken, { left = [], entered = [], backward = false }) {
  const n = new Set(removed);
  for (const p of left) { if (backward && taken[p.id]) n.delete(p.id); else n.add(p.id); }
  if (backward) for (const p of entered) n.delete(p.id);
  return n;
}

// 이미 내려간 투수 명단: want = 이 시점에 내려간 투수들, prevLive = 지난 동기화에서 동기화가 넣어 둔 id.
// 동기화가 넣었던 id 중 이 시점에 더는 내려가 있지 않은 투수(뒤로 돌린 경우)는 다시 꺼내고, 수동으로 넣은 항목은 건드리지 않는다.
export function pitchersOutAfter(removed, prevLive, want, curId = null) {
  const n = new Set(removed);
  for (const id of prevLive) if (!want.has(id)) n.delete(id);
  for (const id of want) n.add(id);
  if (curId != null) n.delete(curId);
  const same = n.size === removed.size && [...n].every((x) => removed.has(x));
  return { removed: same ? removed : n, live: want };
}

// 투구수: 동기화가 넣었던 항목 중 이 시점의 피드에 없는 것(아직 던지지 않은 투수)은 지우고, 이번 값으로 덮어쓴다
export function liveCountsAfter(counts, prevKeys, pc) {
  const next = { ...counts };
  for (const k of prevKeys) if (!(k in pc)) delete next[k];
  Object.assign(next, pc);
  return { counts: next, keys: new Set(Object.keys(pc)) };
}

// 3아웃으로 반이닝이 끝난 시점이면 앱 상태를 바로 다음 반이닝(공수 교대: 아웃 0·주자 없음·0-0, 새로 공격하는 팀의 다음 타자)으로 바꿔 돌려준다.
// 투수 교체는 보통 이 3아웃 직후~다음 반이닝 첫 화면 사이에 일어나, 교대를 먼저 해야 '내려가기 전 투수' 기준으로 교체 추천이 계산된다.
// 투수 id 는 그대로 둔다(피드는 이때 상대 팀 투수를 내려주므로 앱이 수비 팀 명단에 없는 투수로 보고 무시함).
export function advanceIfHalfOver(live) {
  if (!live || live.outs < 3 || live.state === "Final") return live;
  const nextBat = live.top ? "home" : "away";      // 다음 반이닝에 공격하는 팀
  const ord = live.order?.[nextBat] || [];
  const last = [...(live.plays || [])].reverse().find((p) => ord.some((c) => c.id === p.batterId));
  let i = last ? ord.findIndex((c) => c.id === last.batterId) : -1;
  const lead = ord.length ? (last ? (i >= 0 ? ord[(i + 1) % ord.length] : null) : ord[0]) : null;   // 아직 타석이 없으면 1번 타자
  return {
    ...live, top: !live.top, inning: live.top ? live.inning : live.inning + 1, outs: 0, balls: 0, strikes: 0,
    runners: { first: null, second: null, third: null },
    batterId: lead ? lead.id : null, batterName: lead ? lead.name ?? null : null, ended: false, nextBatter: null, advanced: true,
  };
}
