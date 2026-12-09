import test from "node:test";
import assert from "node:assert/strict";
import { saveSituation } from "../src/saveRule.js";

const s = (us, them, runners = 0) => ({ scoreUs: us, scoreThem: them, first: runners > 0, second: runners > 1, third: runners > 2 });
test("saveSituation: 동점·뒤진 경기는 세이브 상황이 아니다", () => {
  assert.equal(saveSituation(s(3, 3)), false);
  assert.equal(saveSituation(s(2, 5, 3)), false);
});
test("saveSituation: 1~3점 리드는 세이브 상황", () => {
  assert.equal(saveSituation(s(4, 3)), true);
  assert.equal(saveSituation(s(6, 3)), true);
});
test("saveSituation: 4점 이상 리드는 동점 가능 주자가 있을 때만", () => {
  assert.equal(saveSituation(s(7, 3, 0)), false);   // 4점 리드, 주자 없음: 타자+다음 타자 2명뿐
  assert.equal(saveSituation(s(7, 3, 1)), false);   // 4점, 주자 1: 3명 → 3점까지만 동점
  assert.equal(saveSituation(s(7, 3, 2)), true);    // 4점, 주자 2: 2+2=4 득점 가능
  assert.equal(saveSituation(s(8, 3, 2)), false);   // 5점, 주자 2
  assert.equal(saveSituation(s(8, 3, 3)), true);    // 5점, 만루: 3+2=5
  assert.equal(saveSituation(s(9, 3, 3)), false);   // 6점, 만루
});
