import { zoneAdvice } from "../src/pitchAdvice.js";
import assert from "node:assert/strict";
import { test } from "node:test";

const data = {
  PITCHER_PITCH_ZONE: { p1: { FF: { 5: 0.3, 7: 0.3, 9: 0.2, 12: 0.2 } } },
  BATTER_ZONE: { b1: { 5: 0.2, 7: 0.9, 9: 0.5 } },   // 타자 개인 값은 순위에 쓰지 않는다
  BATTER_PROFILE2: { b1: { xwobaOverall: 0.33 } },
  LEAGUE_ZONE: { 5: 0.39, 7: 0.29, 9: 0.28, 12: 0.32 },
};
const args = { batterId: "b1", pitcherId: "p1", type: "FF", side: "R" };

test("수비: 리그 평균이 낮은 존부터", () => {
  const z = zoneAdvice(data, { ...args, mode: "defense" });
  assert.deepEqual(z.map((x) => x.zone), ["9", "7", "5"]);   // 존 밖(12)은 항상 제외
});
test("공격: 리그 평균이 높은 존부터", () => {
  const z = zoneAdvice(data, { ...args, mode: "offense" });
  assert.deepEqual(z.map((x) => x.zone), ["5", "7", "9"]);
});
test("리그 값이 없으면 타자 존 값으로 대신한다", () => {
  const z = zoneAdvice({ ...data, LEAGUE_ZONE: undefined }, { ...args, mode: "defense" });
  assert.equal(z[0].zone, "5");
});

import { recommend } from "../src/pitchAdvice.js";
const mk = (dmg) => ({ n: 1000, swing: 0.5, whiff: 0.1, bip: 0.2, gb: 0.1, air: 0.1, k: 0.05, dmg });
const rdata = {
  LEAGUE_PITCH_METRICS: { all: { FF: mk(0.08), SI: mk(0.08), SL: mk(0.02) }, start: { FF: mk(0.08), SI: mk(0.08), SL: mk(0.02) } },
  PITCHER_ARSENAL: { p1: { FF: 0.4, SI: 0.35, SL: 0.25 } },
  PITCHER_PITCH_ZONE: { p1: { FF: { 5: 0.5, 7: 0.5 }, SI: { 9: 0.6, 5: 0.4 }, SL: { 1: 1 } } },
  LEAGUE_ZONE: { 1: 0.2, 5: 0.39, 7: 0.29, 9: 0.28 },
};
test("공격: 칠 만한 구종 전부의 코스가 나온다 (구종 표시 포함)", () => {
  const r = recommend(rdata, { mode: "offense", balls: 0, strikes: 0, side: "R", batterId: "b1", pitcherId: "p1" });
  assert.ok(r.ok && r.look.length === 2);
  const types = [...new Set(r.zones.map((z) => z.type))].sort();
  assert.deepEqual(types, r.look.map((x) => x.type).sort());
  assert.ok(r.zones.every((z) => z.type && z.zone));
});
test("수비: 가장 좋은 던질 구종 하나의 코스만", () => {
  const r = recommend(rdata, { mode: "defense", balls: 0, strikes: 0, side: "R", batterId: "b1", pitcherId: "p1" });
  assert.equal(new Set(r.zones.map((z) => z.type)).size, r.zones.length ? 1 : 0);
});
