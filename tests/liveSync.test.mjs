import test from "node:test";
import assert from "node:assert/strict";
import { benchAfter, removedAfter, pitchersOutAfter, liveCountsAfter } from "../src/liveSync.js";

const P = (id) => ({ id, name: id });
test("앞으로: 벤치 선수가 라인업에 들어가면 벤치에서 빠지고, 나간 선수는 제외 명단에 들어간다", () => {
  const taken = {}; const bench = [P("bFortes"), P("bOther")];
  const ch = { left: [P("bHicks")], entered: [P("bFortes")], backward: false };
  assert.deepEqual(benchAfter(bench, taken, ch).map((p) => p.id), ["bOther"]);
  assert.deepEqual([...removedAfter(new Set(), taken, ch)], ["bHicks"]);
});
test("뒤로: 대주자로 들어갔던 선수는 벤치로 돌아오고, 원래 선수는 제외 명단에서 빠진다", () => {
  const taken = { bFortes: P("bFortes") };   // 앞으로 갈 때 벤치에서 빠지며 기록됨
  const ch = { left: [P("bFortes")], entered: [P("bHicks")], backward: true };
  assert.deepEqual(benchAfter([P("bOther")], taken, ch).map((p) => p.id), ["bOther", "bFortes"]);
  assert.deepEqual([...removedAfter(new Set(["bHicks"]), taken, ch)], []);
});
test("뒤로: 원래 벤치 출신이 아닌 선수가 나가면 벤치로 돌아오지 않고 제외 명단에 들어간다", () => {
  const ch = { left: [P("bX")], entered: [P("bY")], backward: true };
  assert.deepEqual(benchAfter([], {}, ch), []);
  assert.deepEqual([...removedAfter(new Set(), {}, ch)], ["bX"]);
});
test("뒤로 두 번: 교체가 겹쳐 일어난 경우도 한 단계씩 되돌아간다", () => {
  // A(선발) → B(대타) → C(대주자). 앞으로 가며 B, C 가 벤치에서 빠졌다고 기록
  const taken = { B: P("B"), C: P("C") };
  let bench = [], removed = new Set(["A", "B"]);
  let ch = { left: [P("C")], entered: [P("B")], backward: true };   // C → B 로 되돌림
  bench = benchAfter(bench, taken, ch); removed = removedAfter(removed, taken, ch);
  assert.deepEqual(bench.map((p) => p.id), ["C"]); assert.deepEqual([...removed], ["A"]);
  ch = { left: [P("B")], entered: [P("A")], backward: true };      // B → A 로 되돌림
  bench = benchAfter(bench, taken, ch); removed = removedAfter(removed, taken, ch);
  assert.deepEqual(bench.map((p) => p.id), ["C", "B"]); assert.deepEqual([...removed], []);
});
test("투수 명단: 뒤로 돌리면 아직 던지지 않은 투수는 다시 후보로 돌아오고, 수동 제외는 유지", () => {
  let r = new Set(["pManual"]); let live = new Set();
  ({ removed: r, live } = pitchersOutAfter(r, live, new Set(["pA", "pB"]), "pC"));   // A→B→C 까지 진행
  assert.deepEqual([...r].sort(), ["pA", "pB", "pManual"]);
  ({ removed: r, live } = pitchersOutAfter(r, live, new Set(), "pA"));                // A 가 던지던 때로 되돌림
  assert.deepEqual([...r], ["pManual"]);
  ({ removed: r, live } = pitchersOutAfter(r, live, new Set(["pA"]), "pB"));          // B 가 던지던 때
  assert.deepEqual([...r].sort(), ["pA", "pManual"]);
});
test("투구수: 뒤로 돌리면 아직 던지지 않은 투수의 투구수는 지운다", () => {
  let { counts, keys } = liveCountsAfter({ pManual: 5 }, new Set(), { pA: 90, pB: 12 });
  assert.deepEqual(counts, { pManual: 5, pA: 90, pB: 12 });
  ({ counts, keys } = liveCountsAfter(counts, keys, { pA: 60 }));
  assert.deepEqual(counts, { pManual: 5, pA: 60 });
});
