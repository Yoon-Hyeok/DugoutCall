import test from "node:test";
import assert from "node:assert/strict";
import { classifySub, subKindOf } from "../src/subKind.js";

const base = { weBat: true, newId: 10, batterId: 99, runnerIds: [], oldPos: "LF", newPos: "LF" };
test("공격 중 새 선수가 지금 타자면 대타", () => assert.equal(classifySub({ ...base, newId: 99, newPos: "PH" }), "pinch"));
test("공격 중 새 선수가 베이스 위에 있으면 대주자", () => assert.equal(classifySub({ ...base, runnerIds: [55, 10], newPos: "PR" }), "run"));
test("수비 중 교체는 대수비", () => assert.equal(classifySub({ ...base, weBat: false }), "field"));
test("공격 중이라도 수비 위치만 바뀌었으면 대수비", () => assert.equal(classifySub({ ...base, newPos: "RF" }), "field"));
test("어느 것도 아니면 기타", () => assert.equal(classifySub(base), "other"));
test("대타 판정이 대주자보다 먼저", () => assert.equal(classifySub({ ...base, newId: 99, runnerIds: [99] }), "pinch"));
test("subKindOf: 투수는 slotIndex -1, 구분 없으면 기타", () => {
  assert.equal(subKindOf({ slotIndex: -1 }), "pitch");
  assert.equal(subKindOf({ slotIndex: 3, subKind: "run" }), "run");
  assert.equal(subKindOf({ slotIndex: 3 }), "other");
});

import { compareReview, halfIdx } from "../src/subKind.js";
const ep = (kind, curName, over = {}) => ({ kind, curName, bestName: "대체", inning: 8, half: "bottom", lastInning: 8, lastHalf: "bottom", startSig: 100, paDone: 5, ...over });
const act = (slotIndex, outName, subKind, over = {}) => ({ slotIndex, outName, inName: "교체", subKind, inning: 8, half: "bottom", sig: 120, paDone: 5, ...over });
test("compareReview: 같은 종류·같은 선수의 교체만 일치", () => {
  const rows = compareReview([ep("run", "김"), ep("field", "박"), ep("pinch", "이")], [act(2, "김", "run"), act(5, "박", "pinch"), act(1, "이", "pinch")]);
  const byKind = Object.fromEntries(rows.filter((r) => r.type === "app").map((r) => [r.ep.kind, !!r.hit]));
  assert.deepEqual(byKind, { run: true, field: false, pinch: true });   // 박은 대타로 바뀌었으므로 대수비 검토와는 불일치
  const actual = rows.filter((r) => r.type === "actual");
  assert.equal(actual.length, 1);
  assert.equal(actual[0].kind, "pinch");   // 박의 대타 교체는 앱이 검토하지 않은 '감독만 교체'
});
test("compareReview: 검토를 시작한 그 타석 안의 교체만 일치", () => {
  const appRow = (eps, subs) => compareReview(eps, subs).find((r) => r.type === "app");
  assert.ok(appRow([ep("pitch", "투")], [act(-1, "투", undefined)]).hit);                       // 같은 타석(끝난 타석 수 5)
  assert.equal(appRow([ep("pitch", "투")], [act(-1, "투", undefined, { paDone: 6 })]).hit, null);   // 그 타석이 끝난 뒤(다음 타자) 교체
  assert.equal(appRow([ep("run", "김")], [act(2, "김", "run", { sig: 50 })]).hit, null);       // 검토 시작(sig 100) 전의 교체
  assert.equal(appRow([ep("run", "김", { paDone: null })], [act(2, "김", "run", { paDone: null })]).hit, null);   // 타석 정보가 없으면 일치로 보지 않음
});
test("halfIdx: 초 < 말 < 다음 회 초", () => assert.ok(halfIdx(8, "top") < halfIdx(8, "bottom") && halfIdx(8, "bottom") < halfIdx(9, "top")));

import { modeMatchesHalf } from "../src/subKind.js";
test("modeMatchesHalf: 12회말(홈팀 공격)에 우리가 홈팀이면 수비 모드는 맞지 않다", () => {
  assert.equal(modeMatchesHalf("defense", "bottom", true), false);   // 이닝은 말로 넘어갔는데 모드가 아직 수비
  assert.equal(modeMatchesHalf("offense", "bottom", true), true);
  assert.equal(modeMatchesHalf("defense", "top", true), true);       // 초: 홈팀은 수비
  assert.equal(modeMatchesHalf("offense", "top", false), true);      // 초: 원정팀은 공격
  assert.equal(modeMatchesHalf("offense", "bottom", false), false);
});

import { openOrReuse } from "../src/subKind.js";
test("openOrReuse: 같은 이닝·같은 항목은 새 줄 없이 기존 구간을 다시 연다", () => {
  const ep = (sig, open = true) => ({ kind: "pinch", key: "pinch:b1", inning: 12, half: "bottom", startSig: sig, lastSig: sig, open, bestName: "W", lastInning: 12, lastHalf: "bottom" });
  let log = openOrReuse([], ep(600));
  log[0].open = false;
  log = openOrReuse(log, ep(610));
  assert.equal(log.length, 1); assert.equal(log[0].open, true); assert.equal(log[0].startSig, 600); assert.equal(log[0].lastSig, 610);
  log = openOrReuse(log, { ...ep(5), inning: 11 });
  assert.equal(log.length, 2);
});
test("openOrReuse: 같은 타자가 한 이닝에 두 번 타석에 서면 대타 검토는 별개 줄", () => {
  const ep = (pa) => ({ kind: "pinch", key: "pinch:b1", inning: 12, half: "bottom", pa, startSig: pa * 10, lastSig: pa * 10, open: true, bestName: "W", lastInning: 12, lastHalf: "bottom" });
  let log = openOrReuse([], ep(2)); log[0].open = false;
  assert.equal(openOrReuse(log, ep(2)).length, 1);
  assert.equal(openOrReuse(log, ep(9)).length, 2);
});

import { resultOfEpisode } from "../src/subKind.js";
test("resultOfEpisode: 검토 시작 시점에 진행 중이던 타석의 결과를 찾는다", () => {
  const plays = [{ idx: 0, batterId: 1 }, { idx: 1, batterId: 2 }, { idx: 2, batterId: 3, eventType: "single" }, { idx: 3, batterId: 3 }];
  assert.equal(resultOfEpisode(plays, { batterId: 3, paDone: 2 }).idx, 2);   // 두 타석 끝난 뒤 시작 -> 세 번째 타석
  assert.equal(resultOfEpisode(plays, { batterId: 3, paDone: 3 }).idx, 3);   // 같은 타자의 다음 타석
  assert.equal(resultOfEpisode(plays, { batterId: 9, paDone: 0 }), null);    // 아직 끝나지 않았거나 못 찾음
  assert.equal(resultOfEpisode(plays, { batterId: 3, paDone: null }), null);
});
