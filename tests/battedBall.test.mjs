import test from "node:test";
import assert from "node:assert/strict";
import { barrelBands, batted } from "../src/battedBall.js";

test("barrelBands: 속도 순으로 정렬하고, 규칙을 어기는 고속 구간부터는 근사로 이어 그린다", () => {
  const b = barrelBands({ 100: [24, 33], 98: [26, 30], 99: [25, 31] });
  assert.deepEqual(b.slice(0, 3).map((x) => x.v), [98, 99, 100]);
  assert.equal(b[b.length - 1].v, 119);
  assert.ok(b.every((x, i) => i === 0 || (x.hi >= b[i - 1].hi && x.lo <= b[i - 1].lo)));   // 위 끝은 커지고 아래 끝은 작아진다
  assert.ok(b.every((x) => x.hi <= 50 && x.lo >= 8 || x.v <= 100));
  assert.deepEqual(barrelBands(null), []);
  const sparse = barrelBands({ 98: [25, 31], 99: [24, 33], 100: [23, 34], 101: [22, 30] });   // 101 에서 위 끝이 줄어듦 → 근사
  assert.equal(sparse.find((x) => x.v === 101).hi, 35.5);
});
test("batted: 배럴·강한 타구·그 외로 나누고 배럴을 맨 뒤에 둔다", () => {
  const { pts, count } = batted([1010, 270, 1, 960, 100, 0, 800, -50, 0]);
  assert.deepEqual(count, { barrel: 1, hard: 1, other: 1 });
  assert.equal(pts[2].kind, "barrel");
  assert.equal(pts[0].ev, 80);
  assert.equal(pts[2].la, 27);
});
