import test from "node:test"; import assert from "node:assert/strict";
import { advanceIfHalfOver } from "../src/liveSync.js";
const ord = (ids) => ids.map((id) => ({ id }));
const base = { state: "Live", inning: 9, top: true, outs: 3, balls: 1, strikes: 1, runners: { first: 5, second: null, third: null }, batterId: 11, pitcherId: 99,
  order: { away: ord([11, 12, 13, 14, 15, 16, 17, 18, 19]), home: ord([21, 22, 23, 24, 25, 26, 27, 28, 29]) },
  plays: [{ batterId: 21 }, { batterId: 11 }, { batterId: 27 }, { batterId: 12 }] };
test("초 3아웃 → 같은 이닝 말, 홈팀 마지막 타자 다음 타순", () => {
  const r = advanceIfHalfOver(base);
  assert.equal(r.top, false); assert.equal(r.inning, 9); assert.equal(r.outs, 0); assert.equal(r.batterId, 28);
  assert.deepEqual(r.runners, { first: null, second: null, third: null }); assert.equal(r.pitcherId, 99); assert.equal(r.balls, 0);
});
test("말 3아웃 → 다음 이닝 초, 원정팀 다음 타순(9번 다음은 1번)", () => {
  const r = advanceIfHalfOver({ ...base, top: false, plays: [{ batterId: 19 }] });
  assert.equal(r.top, true); assert.equal(r.inning, 10); assert.equal(r.batterId, 11);
});
test("상대 타석이 아직 없으면 1번 타자, 3아웃이 아니거나 종료면 그대로", () => {
  assert.equal(advanceIfHalfOver({ ...base, plays: [] }).batterId, 21);
  const a = { ...base, outs: 2 }; assert.equal(advanceIfHalfOver(a), a);
  const f = { ...base, state: "Final" }; assert.equal(advanceIfHalfOver(f), f);
});
