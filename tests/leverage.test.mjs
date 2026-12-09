import fs from "node:fs";
import { leverageOf, leverageIndex, liToScore, homeDiff } from "../src/leverage.js";
const table = JSON.parse(fs.readFileSync(new URL("../src/data/leverage.json", import.meta.url)));
let pass = 0, fail = 0;
const ok = (c, m) => { if (c) pass++; else { fail++; console.log("FAIL", m); } };
const S = (o = {}) => ({ inning: 1, half: "top", outs: 0, first: false, second: false, third: false, scoreUs: 0, scoreThem: 0, ...o });

// 홈/원정 판정: 우리 공격+말 = 홈, 수비+초 = 홈
ok(homeDiff(S({ half: "bottom", scoreUs: 3, scoreThem: 1 }), "offense") === 2, "offense bottom = home");
ok(homeDiff(S({ half: "top", scoreUs: 3, scoreThem: 1 }), "defense") === 2, "defense top = home");
ok(homeDiff(S({ half: "top", scoreUs: 3, scoreThem: 1 }), "offense") === -2, "offense top = away");

// 상식 비교
const late = leverageIndex(table, S({ inning: 9, half: "bottom", outs: 1, first: true, second: true, third: true }), "offense");
const early = leverageIndex(table, S({}), "offense");
ok(late > 4 && early < 1.1, `late ${late} early ${early}`);
const blowout = leverageIndex(table, S({ inning: 7, half: "top", outs: 1, first: true, second: true, third: true, scoreUs: 0, scoreThem: 8 }), "offense");
ok(blowout < 0.6, `blowout ${blowout}`);
// 같은 만루라도 점수차 큰 쪽이 낮다
const close = leverageIndex(table, S({ inning: 7, half: "top", outs: 1, first: true, second: true, third: true, scoreUs: 3, scoreThem: 4 }), "offense");
ok(close > blowout * 3, `close ${close} blowout ${blowout}`);
// 홈/원정 반대 입장에서도 같은 상황이면 같은 값 (우리 수비·말 = 원정, 점수 같음)
const a = leverageIndex(table, S({ inning: 9, half: "top", outs: 2, second: true, scoreUs: 2, scoreThem: 2 }), "offense");
const b = leverageIndex(table, S({ inning: 9, half: "top", outs: 2, second: true, scoreUs: 2, scoreThem: 2 }), "defense");
ok(Math.abs(a - b) < 1e-9, "tie symmetric");
// 환산 점수는 LI 에 대해 단조 증가, 경계값에서 정확히 일치
let prev = -1, mono = true;
for (let li = 0; li < 12; li += 0.1) { const s = liToScore(li, table.anchors); if (s < prev) mono = false; prev = s; }
ok(mono, "monotonic");
for (const [li, sc] of table.anchors) ok(Math.abs(liToScore(li, table.anchors) - sc) < 1e-9, `anchor ${sc}`);
// 경계값: 6점=LI 0.85, 8점=LI 2.0(일반 High), 10점=LI 2.5, 13점=LI 4.0
ok(JSON.stringify(table.anchors) === JSON.stringify([[table.anchors[0][0], 3], [0.85, 6], [2, 8], [2.5, 10], [4, 13]]), "anchors " + JSON.stringify(table.anchors));
ok(Math.abs(liToScore(2.0, table.anchors) - 8) < 1e-9 && Math.abs(liToScore(2.5, table.anchors) - 10) < 1e-9, "8점=LI 2.0, 10점=LI 2.5");
// 단계
ok(leverageOf(table, S({}), "offense").level === "보통" || leverageOf(table, S({}), "offense").level === "낮음", "1회 초 낮음~보통");
ok(leverageOf(table, S({ inning: 9, half: "bottom", outs: 1, first: true, second: true, third: true }), "offense").level === "매우 높음", "9말 만루 매우 높음(LI 5.5)");
const hi = leverageOf(table, S({ inning: 9, half: "bottom", outs: 1, first: true }), "offense");
ok(hi.level === "높음" && hi.rank === 4 && hi.li >= 2.5 && hi.li < 4.0, `9말 동점 1사 1루 = 높음 (${hi.li}, ${hi.level})`);
const mid = leverageOf(table, S({ inning: 9, half: "bottom" }), "offense");
ok(mid.level === "보통" && mid.rank === 3, `9말 동점 무사 = 보통 (${mid.li}, ${mid.level})`);
ok(leverageOf(table, S({}), "offense").rank <= 3, "1회 초 보통 이하");
// 경계 입력 (연장, 큰 점수차, 3아웃 방어)
ok(Number.isFinite(leverageIndex(table, S({ inning: 15, outs: 3, scoreUs: 30 }), "offense")), "clamped inputs");
const gap = leverageOf(table, S({ inning: 8, half: "bottom", outs: 1, first: true }), "offense");
ok(gap.level === "높음" && gap.score >= 8 && gap.score < 10, `8말 동점 1사 1루 = 높음이지만 추천(10점) 미만 (LI ${gap.li}, ${gap.score.toFixed(1)})`);
console.log(`${pass} passed ${fail} failed`);
process.exit(fail ? 1 : 0);
