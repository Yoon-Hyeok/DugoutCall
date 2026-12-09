import test from "node:test";
import assert from "node:assert/strict";
import { parseWinProb, winProbForUs } from "../src/mlbApi.js";

test("parseWinProb / winProbForUs: 홈 기준 값을 우리 팀 기준으로 바꾼다 (실제 응답 앞 타석 값)", () => {
  const m = parseWinProb([
    { atBatIndex: 0, homeTeamWinProbability: 52.2, awayTeamWinProbability: 47.8, homeTeamWinProbabilityAdded: 2.2 },
    { atBatIndex: 1, homeTeamWinProbability: 53.8, awayTeamWinProbability: 46.2, homeTeamWinProbabilityAdded: 1.6, leverageIndex: 0.63 },
    { atBatIndex: 2, homeTeamWinProbability: 54.8, homeTeamWinProbabilityAdded: 1.0 },
    { atBatIndex: 3 },   // 값이 없는 항목은 건너뜀
  ]);
  assert.equal(m.size, 3);
  assert.equal(m.get(1).li, 0.63);
  assert.ok(Math.abs(m.get(2).away - 45.2) < 1e-9);   // away 가 없으면 100 - home
  const home = winProbForUs(m.get(1), "home");   // 홈이 우리: +1.6, 52.2 -> 53.8
  assert.ok(Math.abs(home.added - 1.6) < 1e-9 && Math.abs(home.before - 52.2) < 1e-9 && home.after === 53.8);
  const away = winProbForUs(m.get(1), "away");   // 원정이 우리: -1.6, 47.8 -> 46.2
  assert.ok(Math.abs(away.added + 1.6) < 1e-9 && Math.abs(away.before - 47.8) < 1e-9 && away.after === 46.2);
  assert.equal(winProbForUs(undefined, "home"), null);
  assert.equal(parseWinProb(null).size, 0);
});
