import test from "node:test";
import assert from "node:assert/strict";
import { densityLevels, HEAT } from "../src/pitchHeat.js";

const cell = (g, x, z) => g.levels[Math.floor((HEAT.Z1 - z) / HEAT.CELL) * g.w + Math.floor((x - HEAT.X0) / HEAT.CELL)];
test("한 곳에 몰린 표본: 중심이 최고 단계, 멀어질수록 낮아지고 먼 곳은 0", () => {
  const p = []; for (let i = 0; i < 80; i++) p.push(Math.round(5 + ((i * 7) % 5) - 2), Math.round(25 + ((i * 3) % 5) - 2));   // (0.5, 2.5) 근처
  const g = densityLevels(p);
  assert.equal(cell(g, 0.5, 2.5), 6);
  assert.ok(cell(g, 0.5, 2.5) > cell(g, 0.85, 2.5));
  assert.ok(cell(g, 0.85, 2.5) >= cell(g, 1.2, 2.5));
  assert.equal(cell(g, -1.8, 4.2), 0);
});
test("표본이 없으면 전부 0, 범위 밖 좌표도 오류 없음", () => {
  assert.ok(densityLevels([]).levels.every((v) => v === 0));
  assert.doesNotThrow(() => densityLevels([300, 20, -400, 90, 0, 80]));
});
