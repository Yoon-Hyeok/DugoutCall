import React, { useState, useMemo, useRef, useEffect } from "react";
import MotionAnalysisTab from "./MotionAnalysisTab";
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell, LabelList } from "recharts";
import { Info, RefreshCw, Swords, Shield, X, Search } from "lucide-react";
import {
  BATTERS,
  PITCHERS,
  TEAMS,
  MODEL_PARAMS,
  BATTER_PROFILE2,
  PITCHER_PROFILE2,
  PITCHER_FINISHER,
  PITCHER_ARSENAL,
  BATTER_PITCHTYPE,
  PITCHER_ZONE,
  BATTER_ZONE,
  LEAGUE_ZONE,
  PITCHER_USAGE_SEASON, PITCH_LOCATIONS, BATTER_SWING_LOC, BATTED_BALLS, BARREL_ZONE, PITCH_MOVEMENT, PITCH_VALUE, LEAGUE_MOVEMENT,
  SAVANT_BATTER,
  SAVANT_PITCHER,
  BVP_MAP,
  PARK_DELTA,
  SPRINT_SPEED,
  FIELDER_DEFENSE,
  CATCHER_CS,
  ROLE_PITCH_BUCKETS,
  UMPIRE_ZONES,
  REST_EFFECTS,
  BATTER_SPRAY,
  PITCHER_COUNT_MIX, PITCHER_PITCH_ZONE, PITCHER_PITCH_METRICS, BATTER_PITCH_METRICS, LEAGUE_PITCH_METRICS, LEVERAGE_TABLE,
  FEATURE_LABELS, rawId, LINEUP_POS, FIELD_POS,
} from "./dataStore";
import { recommend, countBucket, BUCKET_LABEL } from "./pitchAdvice";
import { bullpenStatus, MAX_CONSEC } from "./bullpen";
import { leverageOf } from "./leverage";
import { densityLevels, HEAT } from "./pitchHeat";
import { barrelBands, batted, HARD_HIT_MPH, SWEET_SPOT } from "./battedBall";
import { SUB_KINDS, SUB_KIND_NAME, classifySub, subKindOf, compareReview, modeMatchesHalf, openOrReuse, resultOfEpisode } from "./subKind";
import { saveSituation } from "./saveRule";
import { benchAfter, removedAfter, pitchersOutAfter, liveCountsAfter, advanceIfHalfOver } from "./liveSync";
import { fetchSchedule, fetchBoxscore, fetchRoster, fetchPreviousLineup, fetchLive, fetchTimestamps, koreanPlay, fetchWinProbability, winProbForUs, koreanCall, koreanSub, countAfter, fetchSeasonStats, fetchPersonInfo, fetchMinorStats, fetchPitcherLogDates, consecBefore, toAppOrder, summarizePlays } from "./mlbApi";

/* ============================= 디자인 토큰 (라이트 / 문자중계 스타일) ============================= */
const tokens = `
  @import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=IBM+Plex+Sans+KR:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
  .app-root {
    --bg: #ECEFEC;
    --panel: #FFFFFF;
    --panel-border: #DCE2DD;
    --ink: #0E1A16;
    --ink-soft: #1B2B25;
    --lamp: #F2B33D;
    --accent: #1F5FD6;
    --accent-bg: #EAF1FD;
    --accent-border: #B9D0F7;
    --good: #2B8A3E;
    --good-bg: #E5F4E8;
    --bad: #D63B3B;
    --bad-bg: #FCEBEB;
    --neutral: #9AA4AE;
    --text: #15201C;
    --text-dim: #44544D;
    --text-faint: #7B8A83;
    --mono: 'IBM Plex Mono', ui-monospace, monospace;
    --headline: 'Barlow Condensed', 'IBM Plex Sans KR', sans-serif;
    --body: 'IBM Plex Sans KR', 'Inter', system-ui, sans-serif;
    background: var(--bg);
    color: var(--text);
    font-family: var(--body);
    border-radius: 14px;
    overflow: clip;
    border: 1px solid var(--panel-border);
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }
  .app-root * { box-sizing: border-box; }
  .headline { font-family: var(--headline); letter-spacing: 0.02em; font-weight: 600; font-variant-numeric: tabular-nums; }
  .mono { font-family: var(--mono); font-variant-numeric: tabular-nums; }
  .scrollhide::-webkit-scrollbar { height: 6px; width: 6px; }
  .scrollhide::-webkit-scrollbar-thumb { background: #BCC6C0; border-radius: 4px; }
  select, input[type=number], input[type=text] {
    background: #F7F9F7;
    border: 1px solid #CBD3CD;
    color: var(--text);
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 13px;
    font-family: var(--body);
    transition: border-color .12s ease, box-shadow .12s ease;
  }
  select:focus, input:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px rgba(31,95,214,0.16); }
  .tab-btn { transition: background-color .12s ease, border-color .12s ease, color .12s ease, transform .06s ease; cursor: pointer; font-family: var(--body); }
  .tab-btn:hover:not(:disabled) { border-color: #9FB3A9 !important; }
  .tab-btn:active:not(:disabled) { transform: translateY(1px); }
  .tab-btn:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
  .card { background: var(--panel); border: 1px solid var(--panel-border); border-radius: 10px; box-shadow: 0 1px 0 rgba(14,26,22,0.04); }
  .pill { border-radius: 999px; padding: 2px 10px; font-size: 11px; font-weight: 600; display: inline-flex; align-items: center; gap: 4px; }
  .pick-row:hover { background: #F2F5F3; }
  /* 상단 전광판 */
  .scoreboard { background: var(--ink); color: #E9EFEB; display: flex; align-items: center; justify-content: space-between; gap: 16px; padding: 14px 20px; flex-wrap: wrap; }
  .scoreboard .brand { display: flex; align-items: center; gap: 10px; }
  .scoreboard .brand-mark { width: 9px; height: 9px; border-radius: 50%; background: var(--lamp); box-shadow: 0 0 0 3px rgba(242,179,61,0.22); }
  .scoreboard .brand-name { font-family: var(--headline); font-size: 26px; font-weight: 700; letter-spacing: 0.06em; line-height: 1; }
  .scoreboard .brand-sub { font-size: 11.5px; color: #8FA399; margin-top: 3px; }
  .scoreboard .state { display: flex; align-items: stretch; gap: 1px; background: #26372F; border-radius: 8px; overflow: hidden; }
  .scoreboard .cell { background: var(--ink-soft); padding: 6px 14px; text-align: center; min-width: 64px; }
  .scoreboard .cell .k { font-size: 10.5px; color: #8FA399; }
  .scoreboard .cell .v { font-family: var(--headline); font-size: 22px; font-weight: 600; line-height: 1.1; color: #F4F7F5; }
  .scoreboard .lamps { display: inline-flex; gap: 4px; align-items: center; height: 24px; }
  .scoreboard .lamp { width: 9px; height: 9px; border-radius: 50%; background: #35483F; }
  .scoreboard .lamp.on { background: var(--lamp); box-shadow: 0 0 6px rgba(242,179,61,0.7); }
  @media (prefers-reduced-motion: reduce) { .tab-btn { transition: none; } }
  @media (max-width: 720px) { .scoreboard { padding: 12px 14px; } .scoreboard .state { width: 100%; } .scoreboard .cell { flex: 1; } }
`;

/* ============================= 실데이터 ============================= */
// 투수 결정구(2스트라이크 최다 구종) {투수id: {pt, share}} — 없으면 최다 투구 구종으로 대체
// 암앵글 × 손 상성: 오버핸드일수록 같은손 상대에 불리, 반대손 상대에 유리 (사이드암/언더핸드는 반대). 기울기는 849명 투수 회귀값(p<0.01)
const ARMANGLE_SAME_SLOPE = 0.000336; // 같은손 매치업
const ARMANGLE_OPP_SLOPE = -0.000320; // 반대손 매치업
const ARMANGLE_MEAN = 37.75; // 표본 평균 암앵글(도)
// Statcast 존 코드(포수/투수 시점, 1루측-가운데-3루측 x 상단-가운데-하단) 한글 라벨
const ZONE_LABELS = {
  "1": "좌상단 코스", "2": "상단 중앙 코스", "3": "우상단 코스",
  "4": "좌측 중간 코스", "5": "한가운데", "6": "우측 중간 코스",
  "7": "좌하단 코스", "8": "하단 중앙 코스", "9": "우하단 코스",
  "11": "존 바깥 좌상단 코스", "12": "존 바깥 우상단 코스", "13": "존 바깥 좌하단 코스", "14": "존 바깥 우하단 코스",
};
const PITCH_NAMES_KR = {
  FF: "포심", FA: "패스트볼", SI: "싱커", FC: "커터", SL: "슬라이더", ST: "스위퍼", SV: "슬러브", CU: "커브", CS: "슬로커브",
  KC: "너클커브", CH: "체인지업", FS: "스플리터", FO: "포크볼", KN: "너클볼", EP: "이퓨스",
};

/* ============================= 매칭 계산 로직 ============================= */
function overallRate(player) {
  const sides = Object.values(player.splits || {}).filter(s => s && s.xwoba != null);
  const totalPA = sides.reduce((a, s) => a + s.pa, 0);
  if (!totalPA) return null;
  return sides.reduce((a, s) => a + s.xwoba * s.pa, 0) / totalPA;
}
// 라인업용 타자 점수: 전체 xwOBA에 상대 선발 투구손 스플릿을 pa/(pa+150)만큼 섞음
const LINEUP_SPLIT_K = 150;
function lineupRate(player, oppThrows) {
  const overall = overallRate(player);
  const sp = oppThrows ? player.splits?.[oppThrows] : null;
  if (overall == null || !sp || sp.xwoba == null) return overall;
  const w = sp.pa / (sp.pa + LINEUP_SPLIT_K);
  return sp.xwoba * w + overall * (1 - w);
}
function useLeagueAvg() {
  // 리그 평균 xwOBA = (타자 평균 + 투수 허용 평균) / 2 (명단이 달라 두 값이 조금 달라서 평균을 기준으로 씀)
  return useMemo(() => {
    const weighted = (players) => {
      let pa = 0, sum = 0;
      players.forEach(pl => Object.values(pl.splits).forEach(s => { if (s && s.xwoba != null) { pa += s.pa; sum += s.xwoba * s.pa; } }));
      return pa ? sum / pa : null;
    };
    const vals = [weighted(BATTERS), weighted(PITCHERS)].filter(v => v != null);
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0.315;
  }, []);
}
function effectiveBatSide(batter, pitcherThrows) {
  if (batter.bats === "S") return pitcherThrows === "L" ? "R" : "L";
  return batter.bats;
}
// 손 상대 스플릿은 표본이 작으면 선수 전체 xwOBA 쪽으로 pa/(pa+K)만큼만 반영 (2타석 1.116 같은 값 방지)
const SPLIT_SHRINK_K = LINEUP_SPLIT_K;
// "표본 적음" 표시 기준: 스플릿 15타석 미만(데이터의 lowSample) 또는 선수 전체 프로필 타석이 이 값 미만 (05번 이전 최소 기준 80/120)
const LOW_PROFILE_PA = { batter: 80, pitcher: 120 };
function shrinkSplit(st, player) {
  if (!st || st.xwoba == null) return st;
  const base = overallRate(player);
  if (base == null) return st;
  const w = st.pa / (st.pa + SPLIT_SHRINK_K);
  return { ...st, rawXwoba: st.xwoba, xwoba: Math.round((base * (1 - w) + st.xwoba * w) * 1000) / 1000 };
}
function projectedXwOBA(batter, pitcher, leagueAvg) {
  if (!batter || !pitcher) return null;
  const side = effectiveBatSide(batter, pitcher.throws);
  const bSplit = shrinkSplit(batter.splits[pitcher.throws], batter);
  const pSplit = shrinkSplit(pitcher.splits[side], pitcher);
  if (!bSplit || !pSplit || bSplit.xwoba == null || pSplit.xwoba == null) return null;
  const proj = (bSplit.xwoba * pSplit.xwoba) / leagueAvg;
  return { value: Math.round(proj * 1000) / 1000, bSplit, pSplit, side };
}
function categoryScore(batterMap, pitcherMap, overallFallback) {
  if (!pitcherMap || overallFallback == null) return null;
  let score = 0, total = 0;
  for (const cat of Object.keys(pitcherMap)) {
    const pct = pitcherMap[cat];
    const val = (batterMap && batterMap[cat] != null) ? batterMap[cat] : overallFallback;
    score += pct * val;
    total += pct;
  }
  return total > 0 ? score / total : null;
}
function modelXwOBA(batter, pitcher) {
  const bp = BATTER_PROFILE2[rawId(batter)];
  const pp = PITCHER_PROFILE2[rawId(pitcher)];
  if (!bp || !pp) return null;
  const side = effectiveBatSide(batter, pitcher.throws);
  const platoon = side === pitcher.throws ? 1 : 0;
  const bVsArsenal = categoryScore(BATTER_PITCHTYPE[rawId(batter)], PITCHER_ARSENAL[rawId(pitcher)], bp.xwobaOverall);
  const bVsZone = categoryScore(BATTER_ZONE[rawId(batter)], PITCHER_ZONE[rawId(pitcher)], bp.xwobaOverall);
  const raw = {
    b_ev: bp.ev,
    b_vs_arsenal: bVsArsenal, b_vs_zone: bVsZone,
    p_velo: pp.velo, p_ext: pp.ext,
    p_evallowed: pp.evallowed, p_hardhitallowed: pp.hardhitallowed,
    platoon,
  };
  for (const f of MODEL_PARAMS.features) { if (raw[f] == null) return null; }
  let value = MODEL_PARAMS.intercept;
  const contributions = [];
  MODEL_PARAMS.features.forEach((f, i) => {
    const z = (raw[f] - MODEL_PARAMS.mean[i]) / MODEL_PARAMS.scale[i];
    const contrib = MODEL_PARAMS.coef[i] * z;
    value += contrib;
    contributions.push({ feature: f, contrib });
  });
  contributions.sort((a, b) => Math.abs(b.contrib) - Math.abs(a.contrib));
  return { value: Math.round(value * 1000) / 1000, contributions };
}
function bvpBlend(batter, pitcher, value) {
  const rec = BVP_MAP[`${rawId(batter)}:${rawId(pitcher)}`];
  if (!rec) return { value, bvp: null };
  const [bvpXwoba, pa] = rec;
  // 상대전적은 거의 반영하지 않음 (K=500, 31번 백테스트)
  const w = pa / (pa + 500);
  return { value: Math.round((value * (1 - w) + bvpXwoba * w) * 1000) / 1000, bvp: { xwoba: bvpXwoba, pa, weight: w } };
}
// 주자 상태: 모든 투수 공통 효과만 반영 — 주자 있음 +0.0072 / 없음 −0.0054 (33번)
const RUNNER_ON_EFFECT = 0.0072, RUNNER_OFF_EFFECT = -0.0054;
function runnerAdjustment(pitcher, sit) {
  const anyRunner = !!(sit.first || sit.second || sit.third);
  return { stretch: anyRunner ? RUNNER_ON_EFFECT : RUNNER_OFF_EFFECT, threat: 0, runnerInfo: null, catcherInfo: null, anyRunner };
}
// 스플릿 0.3 : 회귀 모델 0.7 (31번)
const SPLIT_WEIGHT = 0.3;
// 구장 보정: 구장별 (실제 wOBA − xwOBA) 평균을 수축한 값(PARK_DELTA)을 예상 xwOBA에 더함 (22번)
// 3회전째: 투수 공통 효과(+0.029~0.032)의 약 1/4(+0.008)을 모든 투수에 동일하게 적용 (투수별 값은 노이즈). 49번 백테스트: 선발 3회차+ 잔차 +0.005~0.012, 격자 최저 0.004~0.008
const TTOP_GENERIC = 0.008;
function combinedProjection(batter, pitcher, leagueAvg, sit = {}) {
  const split = projectedXwOBA(batter, pitcher, leagueAvg);
  const model = modelXwOBA(batter, pitcher);
  let value = null;
  if (split && model) value = SPLIT_WEIGHT * split.value + (1 - SPLIT_WEIGHT) * model.value;
  else if (split) value = split.value;
  else if (model) value = model.value;

  let ttopApplied = null;
  if (value != null && (sit.faceCountToday || 1) >= 3) {
    value += TTOP_GENERIC; ttopApplied = TTOP_GENERIC;
  }
  let armAnglePlatoonApplied = null;
  let armAngleIsOpposite = null;
  if (value != null) {
    const pp = PITCHER_PROFILE2[rawId(pitcher)];
    const batSide = effectiveBatSide(batter, pitcher.throws);
    const isOpposite = batSide !== pitcher.throws;
    if (pp && pp.armangle != null) {
      const slope = isOpposite ? ARMANGLE_OPP_SLOPE : ARMANGLE_SAME_SLOPE;
      const adj = slope * (pp.armangle - ARMANGLE_MEAN);
      value += adj;
      armAnglePlatoonApplied = adj;
      armAngleIsOpposite = isOpposite;
    }
  }
  // 투구수 피로도는 여기서 적용하지 않고 호출하는 쪽에서 applyPitchCountFatigue()로 선택 적용 (마운드에 있는 투수에게만 의미가 있음)
  let runnerAdj = null;
  if (value != null) {
    const radj = runnerAdjustment(pitcher, sit);
    if (radj.stretch !== 0 || radj.threat !== 0) { value += radj.stretch + radj.threat; runnerAdj = radj; }
  }
  // 득점권·병살·수비·시프트 보정은 백테스트로 효과가 없거나 근거가 약해 제외 (docs/METHODOLOGY.md)
  const defenseApplied = null, defenseWeighted = false;
  let park = null;
  if (value != null && sit.park && PARK_DELTA[sit.park] != null) {
    const d = PARK_DELTA[sit.park];
    value += d;
    park = { team: sit.park, delta: d, factor: 1, impact: d };   // 구장이 예상값을 움직인 양(상대전적 블렌딩 전)
  }
  let bvp = null;
  if (value != null) { const blended = bvpBlend(batter, pitcher, value); value = blended.value; bvp = blended.bvp; }

  return { value: value != null ? Math.round(value * 1000) / 1000 : null, split, model, ttopApplied, armAnglePlatoonApplied, armAngleIsOpposite, runnerAdj, defenseApplied, defenseWeighted, park, bvp };
}
// 타석 결과별 주자 행선지 기본값 (통상적인 진루). 태그업·추가진루 등은 사용자가 직접 수정
function defaultFates(outcomeKey, sit) {
  const { first, second, third } = sit;
  let batter = "out";
  let f = first ? "first" : null, s = second ? "second" : null, t = third ? "third" : null;

  if (outcomeKey === "1B") {
    batter = "first";
    if (third) t = "home";
    if (second) s = "third";
    if (first) f = "second";
  } else if (outcomeKey === "2B") {
    batter = "second";
    if (third) t = "home";
    if (second) s = "home";
    if (first) f = "third";
  } else if (outcomeKey === "3B") {
    batter = "third";
    if (third) t = "home";
    if (second) s = "home";
    if (first) f = "home";
  } else if (outcomeKey === "HR") {
    batter = "home";
    if (third) t = "home";
    if (second) s = "home";
    if (first) f = "home";
  } else if (outcomeKey === "BB" || outcomeKey === "E" || outcomeKey === "HBP") {
    batter = "first";
    if (first) { f = "second"; if (second) { s = "third"; if (third) t = "home"; } }
  } else if (outcomeKey === "SF") {
    batter = "out";
    if (third) t = "home"; // 희생타 기본값: 3루 주자 득점 (태그업)
  } else if (outcomeKey === "SH") {
    batter = "out";
    // 희생번트 기본값: 주자 전원 한 베이스씩 진루 (앞 주자가 막혀 있으면 막힌 만큼만) — 2루 주자가 남아 있는 채로 1루 주자가 2루로 가는 중복 방지
    if (third && second && first) t = "home"; // 만루: 강제 진루로 3루 주자 득점
    const thirdFree = !third || t === "home";
    if (second && thirdFree) s = "third";
    const secondFree = !second || s === "third";
    if (first && secondFree) f = "second";
  } else if (outcomeKey === "CI") {
    batter = "first";   // 타격방해: 출루 + 강제 진루(볼넷과 동일)
    if (first) { f = "second"; if (second) { s = "third"; if (third) t = "home"; } }
  } else if (outcomeKey === "FC") {
    batter = "first";   // 야수선택: 타자는 살고 선행 주자 한 명이 아웃(기본값: 1루 주자, 없으면 가장 앞 주자)
    if (first) f = "out"; else if (second) s = "out"; else if (third) t = "out";
  } else if (outcomeKey === "DP") {
    if (first) f = "out";
  } else if (outcomeKey === "TP") {
    if (first) f = "out";
    if (second) s = "out"; // 삼중살 기본값: 타자 + 1루·2루 주자까지 아웃(상황에 안 맞으면 직접 수정 가능)
  }
  // K/FO/GO/LD: 기본은 주자 전원 그대로 (사용자가 필요하면 직접 진루/아웃으로 바꿀 수 있음)
  return { batter, first: f, second: s, third: t };
}
// 같은 베이스에 주자가 둘 이상 도착하는 행선지 조합 검사 (예: 2루 주자는 그대로 2루인데 1루 주자가 2루로 진루)
function fateConflicts(fates, sit) {
  const seen = {}, dup = new Set();
  const add = (dest) => { if (dest === "first" || dest === "second" || dest === "third") { if (seen[dest]) dup.add(dest); seen[dest] = true; } };
  if (sit.third) add(fates.third || "third");
  if (sit.second) add(fates.second || "second");
  if (sit.first) add(fates.first || "first");
  add(fates.batter);
  return [...dup];
}
// (사용자가 확정한) fates를 실제 결과로 변환: 새 베이스 상태, 아웃 수, 득점(선수별로 누구인지까지)
function applyFates(fates, sit, batter) {
  let outsAdded = 0, runs = 0;
  const scored = [];
  const nb = { first: null, second: null, third: null };
  const occ = { first: false, second: false, third: false }; // 이름 없는 주자도 누상 점유로 남도록 선수 객체와 별개로 기록
  const place = (dest, playerRef) => {
    if (!dest) return;
    if (dest === "out") { outsAdded += 1; return; }
    if (dest === "home") { runs += 1; if (playerRef) scored.push(playerRef); return; }
    const k = dest === "first" ? "first" : dest === "second" ? "second" : "third";
    nb[k] = playerRef; occ[k] = true;
  };
  // 행선지가 지정되지 않은 주자(타격 결과 선택 후 주자를 새로 올린 경우 등)는 그 자리에 그대로 둠 — 사라지지 않게
  if (sit.third) place(fates.third || "third", sit.runner3);
  if (sit.second) place(fates.second || "second", sit.runner2);
  if (sit.first) place(fates.first || "first", sit.runner1);
  place(fates.batter, batter);
  return {
    first: occ.first, second: occ.second, third: occ.third,
    runner1: nb.first, runner2: nb.second, runner3: nb.third,
    outsAdded, runs, scored,
  };
}
// 이닝·초/말·아웃·주자·점수차별 LI 표 조회 (src/leverage.js). 타자 위협도·주자 속도는 표에 없어 반영하지 않음
function leverage(sit, mode) {
  return leverageOf(LEVERAGE_TABLE, sit, mode);
}
function fmt(n) { return n == null ? "-" : n.toFixed(3).replace(/^0/, ""); }
// 투구수 피로도: 투수별 오늘 누적 투구수(pitchCountLog)를 그 투수에게만 적용 (등판 전 후보는 자연히 0)
const DEFENSE_SHRINK = 0.3, DEFENSE_MAX_ADJ = 0.015;   // 필드 표시용 수비 값 (예측에는 미반영)
// 투구수 구간별 예상값 보정은 노이즈라 제외 (투구수 수준 판단·교체 기준에는 사용)
const PITCH_COUNT_SHRINK = 0, PITCH_COUNT_MAX_ADJ = 0.025;
function applyPitchCountFatigue(pitcher, pitchCountLog, value) {
  if (!PITCH_COUNT_SHRINK) return { value, applied: null };
  const n = pitcher ? pitchCountLog[pitcher.id] : null;
  if (value == null || n == null) return { value, applied: null };
  const pp = PITCHER_PROFILE2[rawId(pitcher)];
  const buckets = pp && pp.role ? ROLE_PITCH_BUCKETS[pp.role] : null;
  if (!pp || !pp.pitchCountDelta || !buckets) return { value, applied: null };
  const bucket = buckets.find(b => n <= b.hi) || buckets[buckets.length - 1];
  const delta = pp.pitchCountDelta[bucket.bucket];
  if (delta == null) return { value, applied: null };
  // 구간별 실측 차이는 표본이 작은 구간에서 크게 튀므로(예: -0.2) 보수적으로 줄여서 반영: 30%만 반영하고 ±0.025를 넘지 않게 제한
  const adj = Math.max(-PITCH_COUNT_MAX_ADJ, Math.min(PITCH_COUNT_MAX_ADJ, delta * PITCH_COUNT_SHRINK));
  return { value: Math.round((value + adj) * 1000) / 1000, applied: Math.round(adj * 1000) / 1000 };
}
// 보직별 투구수 수준: 최다권은 실측 최댓값(ROLE_PITCH_BUCKETS), 적음/평균/많음은 아래 고정 기준표
// 포수 팝타임(2루 송구, 초) 리그 평균: 도루 시도 수 가중. 팝타임이 없는 포수는 제외
const LEAGUE_POP_TIME = (() => {
  let sw = 0, w = 0;
  for (const c of Object.values(CATCHER_CS.catchers)) if (c.popTime != null && c.attempts > 0) { sw += c.popTime * c.attempts; w += c.attempts; }
  return w > 0 ? sw / w : null;
})();
const PITCH_LEVEL_THRESHOLDS = {
  "마무리": { low: 7, avg: 12, high: 17 },
  "중간계투": { low: 8, avg: 14, high: 20 },
  "선발": { low: 60, avg: 75, high: 90 },
};
function pitchCountGuidance(pitcher, pitchCountLog) {
  if (!pitcher) return null;
  const n = pitchCountLog[pitcher.id];
  if (n == null) return null;
  const pp = PITCHER_PROFILE2[rawId(pitcher)];
  const role = pp?.role;
  const buckets = role ? ROLE_PITCH_BUCKETS[role] : null;
  const th = role ? PITCH_LEVEL_THRESHOLDS[role] : null;
  if (!th) return { n, role, level: null };
  const maxP = buckets && buckets.length ? buckets[buckets.length - 1].hi : null;
  const avgP = th.avg;
  let level;
  if (maxP != null && n >= maxP) level = "최다권";
  else if (n >= th.high) level = "많음";
  else if (n <= th.low) level = "적음";
  else level = "보통";
  return { n, role, maxP, avgP, level };
}
// 오늘 타석 기록: 결과별 대략적인 wOBA 가중치(표준 선형가중치 근사값)
const AB_OUTCOMES = [
  { key: "1B", label: "1루타", w: 0.883 },
  { key: "2B", label: "2루타", w: 1.244 },
  { key: "3B", label: "3루타", w: 1.569 },
  { key: "HR", label: "홈런", w: 2.004 },
  { key: "BB", label: "볼넷", w: 0.696 },
  { key: "HBP", label: "사구", w: 0.722 },
  { key: "K", label: "삼진", w: 0 },
  { key: "FO", label: "뜬공", w: 0 },
  { key: "GO", label: "땅볼", w: 0 },
  { key: "LD", label: "직선타", w: 0 },
  { key: "DP", label: "병살타", w: 0 },
  { key: "TP", label: "삼중살", w: 0 },
  { key: "SF", label: "희생타", w: 0 },
  { key: "SH", label: "희생번트", w: 0 },
  { key: "E", label: "실책", w: 0 },
  { key: "FC", label: "야수선택", w: 0 },
  { key: "CI", label: "타격방해", w: 0 },
];
const NON_PA = new Set(["SH", "CI"]);   // wOBA 분모에서 제외되는 결과(희생번트·타격방해)
function todayStats(log) {
  if (!log || log.length === 0) return null;
  // 실제 wOBA 공식은 희생번트(SH)를 분모(타석)에서 제외합니다(희생타는 포함) — 여기서도 동일하게 처리
  const countable = log.filter(e => !NON_PA.has(e.outcome));
  if (countable.length === 0) return null;
  const sum = countable.reduce((a, e) => a + (AB_OUTCOMES.find(o => o.key === e.outcome)?.w ?? 0), 0);
  return { woba: sum / countable.length, n: countable.length };
}
// 사후 보정(36번): 리그 평균보다 낮은 예측은 0.73배, 높은 예측은 0.93배로 평균 쪽으로 당김
const CAL_LOW = 0.73, CAL_HIGH = 0.93;
function calibrateProj(v, lg) {
  if (v == null || lg == null) return v;
  const d = v - lg;
  return Math.round((lg + (d < 0 ? CAL_LOW : CAL_HIGH) * d) * 1000) / 1000;
}
// 오늘 기록을 표본 크기 기반 신뢰도로 블렌딩 (표본이 적을수록 거의 반영 안 함)
function applyTodayForm(batter, todayLog, value) {
  const log = todayLog[batter.id];
  const t = todayStats(log);
  if (!t || value == null) return { value, applied: null, stats: null };
  // 표본이 적을수록 반영 비중이 훨씬 더 작아지도록 제곱 형태(n²/(n²+K²)) 사용: 2타석≈3%, 4타석≈10%, 6타석≈20%
  const K = 12;
  const MAX_ADJ = 0.015;   // 한 경기 표본으로 움직일 수 있는 최대 폭(±)
  const w = t.n * t.n / (t.n * t.n + K * K);
  const adj = Math.max(-MAX_ADJ, Math.min(MAX_ADJ, (t.woba - value) * w));
  return { value: Math.round((value + adj) * 1000) / 1000, applied: Math.round(adj * 1000) / 1000, stats: { ...t, weight: w } };
}
// 투수의 오늘 실제 기록: 타자와 달리 "최근 상대한 타석일수록" 조금 더 크게 반영 (최근 투구 내용이 그날 컨디션을 더 잘 보여줌)
function pitcherTodayStats(log) {
  if (!log || log.length === 0) return null;
  const countable = log.filter(e => !NON_PA.has(e.outcome));
  if (countable.length === 0) return null;
  const n = countable.length;
  let wsum = 0, sum = 0;
  countable.forEach((e, i) => {
    const w = Math.pow(0.93, n - 1 - i); // 가장 최근 타석 w=1, 하나씩 과거로 갈수록 0.93배씩 감소 (예전 0.82는 너무 급하게 식어서 완화)
    const val = AB_OUTCOMES.find(o => o.key === e.outcome)?.w ?? 0;
    sum += val * w;
    wsum += w;
  });
  return { woba: sum / wsum, n };
}
// 오늘 투수 기록을 표본 크기 기반 신뢰도로 블렌딩
function applyPitcherTodayForm(pitcher, pitcherTodayLog, value) {
  const log = pitcherTodayLog[pitcher.id];
  const t = pitcherTodayStats(log);
  if (!t || value == null) return { value, applied: null, stats: null };
  // 선발은 한 경기에 20타석 안팎을 상대하므로 표본이 쌓여야 반영하고, 불펜은 원래 3~5타석이라 더 적은 타석에서 반영하되 상한을 더 작게 둠
  // 제곱 형태(n²/(n²+K²))라 타석이 적을수록 반영 비중이 훨씬 작음: 선발 12타석≈8%·20타석≈20%, 불펜 3타석≈2%·5타석≈6%·8타석≈14%
  const isStarter = PITCHER_PROFILE2[rawId(pitcher)]?.role === "선발";
  const K = isStarter ? 40 : 20;
  const MAX_ADJ = isStarter ? 0.02 : 0.01;   // 한 경기 표본으로 움직일 수 있는 최대 폭(±)
  const w = t.n * t.n / (t.n * t.n + K * K);
  let adj = (t.woba - value) * w;
  adj = Math.max(-MAX_ADJ, Math.min(MAX_ADJ, adj));
  const blended = value + adj;
  return { value: Math.round(blended * 1000) / 1000, applied: Math.round(adj * 1000) / 1000, stats: { ...t, weight: w }, cap: MAX_ADJ };
}
// 타자: 실제 수비 기록이 있는 포지션들을 태그로 (여러 개면 "/"로 표시, 기록 없으면 타석 손으로 대체)
function positionTag(player) {
  const id = rawId(player);
  const fielded = Object.keys(FIELDER_DEFENSE[id] || {});
  if (CATCHER_CS.catchers[id]) fielded.unshift("C");
  return fielded.length ? fielded.join("/") : "DH";
}
// 투수 보직: 실제 등판 기록(선발/피니셔 비율) 기반 분류 데이터 사용
function roleTag(player) {
  const pp = PITCHER_PROFILE2[rawId(player)];
  return (pp && pp.role) || "불펜";
}
function playerTag(p) {
  if (p.bats) {
    const handLabel = p.bats === "S" ? "스위치" : p.bats === "L" ? "좌타" : "우타";
    return `${positionTag(p)} · ${handLabel}`;
  }
  const handLabel = p.throws === "L" ? "좌투" : "우투";
  return `${roleTag(p)} · ${handLabel}`;
}
function fielderPositions(player) {
  const id = rawId(player);
  const list = Object.keys(FIELDER_DEFENSE[id] || {});
  if (CATCHER_CS.catchers[id]) list.push("C");
  return list;
}
// 라인업의 각 슬롯이 그 선수가 실제로 소화 가능한 포지션인지 점검 (교체 등으로 안 맞는 자리에 들어간 경우 경고용)
function positionMismatches(order) {
  return order.filter(s => s.player && s.pos && s.pos !== "DH" && !fielderPositions(s.player).includes(s.pos));
}
// 대타 후보가 (1) 이탈하는 타자의 포지션을 직접 볼 수 있거나, (2) 다른 벤치 선수가 그 자리를 커버할 수 있을 때만 "적합"으로 판정
function pinchHitEligible(candidate, slotPos, myBench, lineup = null, slotIdx = -1) {
  if (!slotPos || slotPos === "DH") return true; // DH 자리는 수비 공백이 발생하지 않음
  if (fielderPositions(candidate).includes(slotPos)) return true;
  if (myBench.some(p => p.id !== candidate.id && fielderPositions(p).includes(slotPos))) return true;
  // 연쇄 이동까지 포함: 교체 후 모든 수비 포지션(DH 제외)에 서로 다른 선수를 배정할 수 있으면 공백이 아님 (이분 매칭)
  // 선수 풀 = 남는 선발(자기 현재 포지션은 그대로 가능) + 대타로 들어간 후보 + 나머지 벤치(공백을 메우는 용도)
  if (lineup) {
    const need = lineup.map((sl, i) => (sl?.player && sl.pos && sl.pos !== "DH" ? sl.pos : null)).filter(Boolean);
    const pool = [];
    lineup.forEach((sl, i) => { if (i !== slotIdx && sl?.player) pool.push(new Set([...fielderPositions(sl.player), ...(sl.pos && sl.pos !== "DH" ? [sl.pos] : [])])); });
    pool.push(new Set(fielderPositions(candidate)));
    myBench.forEach(p => { if (p.id !== candidate.id) pool.push(new Set(fielderPositions(p))); });
    const owner = new Array(pool.length).fill(-1);   // 선수 → 맡은 포지션 번호
    const tryAssign = (pi, seen) => {
      for (let j = 0; j < pool.length; j++) {
        if (!pool[j].has(need[pi]) || seen.has(j)) continue;
        seen.add(j);
        if (owner[j] < 0 || tryAssign(owner[j], seen)) { owner[j] = pi; return true; }
      }
      return false;
    };
    return need.every((_, pi) => tryAssign(pi, new Set()));
  }
  return false;
}
// 타순 역할 적합도 기반 재배치 제안(단순 휴리스틱): 1-2번은 출루/컨택, 3-5번은 파워, 나머지는 잔여
// 타순 재배치 제안: 실제 "이 선수가 가장 많이 섰던 타순" 데이터가 있으면 그 자리를 최우선으로 배정하고,
// 겹치거나 데이터가 없는 선수는 테이블/파워 점수 기반으로 빈 자리 중 가장 가까운 곳을 채웁니다.
function battingOrderSuggestion(order, oppThrows = null) {
  const filled = order.filter(s => s.player);
  if (filled.length < 9) return null;
  const scored = filled.map(s => {
    const bp = BATTER_PROFILE2[rawId(s.player)] || {};
    // 점수 = xwOBA(상대 선발 투구손 스플릿 반영) + 타구속도 소폭 가산(리그 평균 88.8mph 기준 1SD당 +0.004). 헛스윙율·하드히트율은 모델에서 제외했으므로 쓰지 않음
    const power = ((bp.ev ?? 88.8) - 88.8) / 2.7 * 0.004;
    const table = lineupRate(s.player, oppThrows) ?? bp.xwobaOverall ?? 0.31;
    // 투구손별 타순은 백테스트에서 실제 타순과의 일치가 전체 최다 출전 타순과 같아(23.5% vs 23.5%) 쓰지 않음
    return { player: s.player, pos: s.pos, power, table, slot: bp.lineupSlot ?? null };
  });

  const assigned = new Array(9).fill(null);
  let remaining = [...scored];

  // 1단계: 실제 최다 출전 타순이 있는 선수를 그 자리에 우선 배정 (겹치면 테이블+파워 합산 점수로 우선순위)
  for (let slotNum = 1; slotNum <= 9; slotNum++) {
    const candidates = remaining.filter(s => s.slot === slotNum);
    if (candidates.length === 0) continue;
    candidates.sort((a, b) => (b.table + b.power) - (a.table + a.power));
    const chosen = candidates[0];
    assigned[slotNum - 1] = chosen;
    remaining = remaining.filter(s => s !== chosen);
  }

  // 2단계: 남은 선수는 (실제 타순 데이터가 있으면) 가장 가까운 빈 자리에, 없으면 성적 우선으로 남은 자리를 채움
  remaining.sort((a, b) => {
    if ((a.slot != null) !== (b.slot != null)) return a.slot != null ? -1 : 1;
    return (b.table + b.power) - (a.table + a.power);
  });
  for (const s of remaining) {
    const empties = assigned.map((v, i) => (v ? null : i + 1)).filter(Boolean);
    if (empties.length === 0) break;
    const targetSlot = s.slot != null
      ? empties.reduce((best, sl) => (Math.abs(sl - s.slot) < Math.abs(best - s.slot) ? sl : best), empties[0])
      : empties[0];
    assigned[targetSlot - 1] = s;
  }

  return assigned.map(s => ({ player: s.player, pos: s.pos }));
}
// 팀 로스터에서 포지션별 최고 성적 선수를 자동 배정하고, 남는 인원은 DH/잔여로 채운 뒤 타순까지 재배치
function autoLineup(team, oppThrows = null) {
  const roster = BATTERS.filter(p => p.team === team);
  if (roster.length < 9) return null;
  const used = new Set();
  const slots = [];
  for (const pos of ["C", ...FIELD_POS]) {
    const candidates = roster.filter(p => !used.has(p.id) && fielderPositions(p).includes(pos))
      .sort((a, b) => (lineupRate(b, oppThrows) ?? 0) - (lineupRate(a, oppThrows) ?? 0));
    if (candidates.length) { slots.push({ pos, player: candidates[0] }); used.add(candidates[0].id); }
  }
  const rest = roster.filter(p => !used.has(p.id)).sort((a, b) => (lineupRate(b, oppThrows) ?? 0) - (lineupRate(a, oppThrows) ?? 0));
  let dhAssigned = slots.some(s => s.pos === "DH");
  while (slots.length < 9 && rest.length) {
    const p = rest.shift();
    if (!dhAssigned) { slots.push({ pos: "DH", player: p }); dhAssigned = true; }
    else { slots.push({ pos: null, player: p }); }
    used.add(p.id);
  }
  const finalSlots = slots.slice(0, 9);
  const usedIds = finalSlots.map(s => s.player.id);
  const ordered = battingOrderSuggestion(finalSlots, oppThrows) || finalSlots;
  return { order: ordered.slice(0, 9).map(s => ({ pos: s.pos || null, player: s.player })), usedIds };
}
// 직전 경기 라인업을 오늘 라인업 후보로 쓰되, 앱 데이터에 없거나 오늘 1군 로스터에 없는 선수 자리는 같은 포지션의 추천 선수로 대체
// (백테스트: 직전 경기 라인업은 실제 타순과 같은 자리 비율 53%로, 선수 능력 기반 추천 23%보다 훨씬 정확)
function fillLineupGaps(order, team, oppThrows, activeIds) {
  const activeSet = activeIds && activeIds.size ? activeIds : null;
  const ok = (p) => p && (!activeSet || activeSet.has(p.id));
  const used = new Set(order.map(s => s.player).filter(ok).map(p => p.id));
  const pool = BATTERS.filter(p => p.team === team && !used.has(p.id) && (!activeSet || activeSet.has(p.id)))
    .sort((a, b) => (lineupRate(b, oppThrows) ?? 0) - (lineupRate(a, oppThrows) ?? 0));
  let replaced = 0;
  const out = order.map(s => {
    if (ok(s.player)) return s;
    const idx = pool.findIndex(p => !s.pos || s.pos === "DH" || fielderPositions(p).includes(s.pos));
    const k = idx >= 0 ? idx : (pool.length ? 0 : -1);
    if (k < 0) return { pos: s.pos, player: null };
    const [p] = pool.splice(k, 1);
    replaced++;
    return { pos: s.pos, player: p };
  });
  return { order: out, replaced };
}
// 팀 로스터에서 보직(선발/불펜) 데이터를 활용해 선발 1명 + 불펜 상위 몇 명을 자동 배정
function autoStaff(team) {
  const roster = PITCHERS.filter(p => p.team === team);
  const byAllowed = (p) => overallRate(p) ?? 1;
  const starters = roster.filter(p => roleTag(p) === "선발").sort((a, b) => byAllowed(a) - byAllowed(b));
  const relievers = roster.filter(p => roleTag(p) !== "선발").sort((a, b) => byAllowed(a) - byAllowed(b));
  const starter = starters[0] || [...roster].sort((a, b) => byAllowed(a) - byAllowed(b))[0] || null;
  const bullpen = relievers.filter(p => !starter || p.id !== starter.id).slice(0, 5);
  return { starter, bullpen };
}

/* ============================= 공용 UI 조각 ============================= */
function Badge({ children, tone = "neutral" }) {
  const map = {
    good: { bg: "var(--good-bg)", color: "var(--good)" },
    bad: { bg: "var(--bad-bg)", color: "var(--bad)" },
    neutral: { bg: "#F1F3F5", color: "var(--text-dim)" },
    accent: { bg: "var(--accent-bg)", color: "var(--accent)" },
  };
  const s = map[tone];
  return <span className="pill" style={{ background: s.bg, color: s.color }}>{children}</span>;
}
function StepBtn({ onClick, children }) {
  return (
    <button onClick={onClick} className="tab-btn" style={{
      width: 22, height: 22, borderRadius: 6, border: "1px solid #D1D6DB", background: "#FFFFFF",
      color: "var(--text-dim)", fontSize: 13, lineHeight: 1, display: "flex", alignItems: "center", justifyContent: "center"
    }}>{children}</button>
  );
}
function TeamSelect({ value, onChange, placeholder = "팀 선택" }) {
  return (
    <select value={value || ""} onChange={e => onChange(e.target.value || null)} style={{ width: "100%" }}>
      <option value="">{placeholder}</option>
      {TEAMS.map(t => <option key={t} value={t}>{t}</option>)}
    </select>
  );
}
// 악센트 무시 검색용 정규화 (Márquez → marquez)
const normName = (t) => String(t || "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
function PlayerPicker({ pool, onAdd, excludeIds = [], placeholder, statLabel = "종합 xwOBA", team = null, onTeamChange = null, statFn = null, statFmt = null, multiSelect = false }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const containerRef = useRef(null);
  useEffect(() => {
    function handleOutside(e) {
      if (containerRef.current && !containerRef.current.contains(e.target)) setOpen(false);
    }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);
  const getStat = statFn || overallRate;
  const fmtStat = statFmt || fmt;
  const filtered = useMemo(() => {
    let base = pool.filter(p => !excludeIds.includes(p.id));
    if (team) base = base.filter(p => p.team === team);
    const query = normName(q.trim());
    if (query.length >= 1) base = base.filter(p => normName(p.name).includes(query));
    else if (!team) return [];
    return [...base].sort((a, b) => (b.pa ?? 0) - (a.pa ?? 0)).slice(0, team && !query ? 40 : 15);
  }, [q, pool, excludeIds, team]);
  return (
    <div ref={containerRef}>
      {onTeamChange && <div style={{ marginBottom: 6 }}><TeamSelect value={team} onChange={onTeamChange} /></div>}
      <div style={{ position: "relative" }}>
        <div style={{ position: "relative" }}>
          <Search size={13} style={{ position: "absolute", left: 9, top: 10, color: "var(--text-faint)" }} />
          <input value={q} onChange={e => { setQ(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)}
            placeholder={placeholder} style={{ width: "100%", paddingLeft: 26 }} />
        </div>
        {open && filtered.length > 0 && (
          <div className="card scrollhide" style={{ width: "100%", marginTop: 4, maxHeight: "min(420px, 55vh)", overflowY: "auto" }}>
            {filtered.map(p => (
              <div key={p.id} className="pick-row" onClick={() => { onAdd(p); setQ(""); if (!multiSelect) setOpen(false); }}
                style={{ padding: "9px 10px", fontSize: 12.5, cursor: "pointer", borderBottom: "1px solid #F5F6F8", display: "flex", justifyContent: "space-between", gap: 8 }}>
                <span>{p.name} <span style={{ color: "var(--text-faint)" }}>({p.team} · {playerTag(p)})</span></span>
                <span className="mono" style={{ color: "var(--text-faint)" }}>{statLabel} {fmtStat(getStat(p))}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
function PlayerSlot({ label, pool, value, onChange, statLabel, statFn = null, statFmt = null, compact = false, lockTeam = null, excludeIds = [] }) {
  const [team, setTeam] = useState(null);
  const effTeam = lockTeam || team;
  const getStat = statFn || overallRate;
  const fmtStat = statFmt || fmt;
  return (
    <div style={{ marginBottom: compact ? 0 : 10 }}>
      {label && <label style={{ fontSize: 11, color: "var(--text-faint)", display: "block", marginBottom: 4 }}>{label}</label>}
      {value ? (
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", background: "#F8F9FA", border: "1px solid #D1D6DB", borderRadius: 8, padding: "7px 10px" }}>
          <span style={{ fontSize: 13 }}>{value.name} <span style={{ color: "var(--text-faint)", fontSize: 12 }}>({value.team} · {playerTag(value)})</span></span>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span className="mono" style={{ fontSize: 12, color: "var(--text-dim)" }}>{statLabel} {fmtStat(getStat(value))}</span>
            <button onClick={() => onChange(null)} style={{ background: "none", border: "none", color: "var(--text-faint)", cursor: "pointer", padding: 2 }}><X size={13} /></button>
          </div>
        </div>
      ) : (
        <PlayerPicker pool={pool} onAdd={onChange} excludeIds={excludeIds} placeholder={lockTeam ? "이름 검색" : "이름 검색 또는 팀 선택"} statLabel={statLabel}
          team={effTeam} onTeamChange={lockTeam ? null : setTeam} statFn={statFn} statFmt={statFmt} />
      )}
    </div>
  );
}
function MiniBarChart({ data, highlightId, unit = "xwOBA" }) {
  return (
    <ResponsiveContainer width="100%" height={Math.max(120, data.length * 34)}>
      <BarChart data={data} layout="vertical" margin={{ left: 0, right: 24, top: 4, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#ECEEF0" horizontal={false} />
        <XAxis type="number" domain={[0.2, 0.45]} tick={{ fill: "#8B95A1", fontSize: 11 }} axisLine={{ stroke: "#D1D6DB" }} tickLine={false} />
        <YAxis type="category" dataKey="name" width={110} tick={{ fill: "#4E5968", fontSize: 12 }} axisLine={false} tickLine={false} />
        <Tooltip contentStyle={{ background: "#FFFFFF", border: "1px solid #D1D6DB", borderRadius: 8, fontSize: 12, boxShadow: "0 2px 8px rgba(20,26,33,0.12)" }}
          labelStyle={{ color: "#1B1D1F" }} formatter={(v) => [v.toFixed(3), unit]} />
        <Bar dataKey="value" radius={[0, 4, 4, 0]}>
          {data.map((d, i) => (<Cell key={i} fill={d.id === highlightId ? "#1B64DA" : "#C7D2DB"} />))}
          <LabelList dataKey="value" position="right" formatter={(v) => v.toFixed(3)} fill="#4E5968" fontSize={11} />
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/* ============================= 베이스 다이아몬드 (주자 배치) ============================= */
function BaseSlot({ pos, baseKey, occupied, player, onSet, searchable, lockTeam, pool, excludeIds = [], align = "center", style, onDropRunner, benchPool, onPinchRun }) {
  const [editing, setEditing] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const containerRef = useRef(null);
  useEffect(() => {
    function handleOutside(e) {
      if (containerRef.current && !containerRef.current.contains(e.target)) setEditing(false);
    }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);
  const speedFmt = (n) => n == null ? "-" : `${n.toFixed(1)}ft/s`;
  const filled = occupied || player;
  const popoverPos = align === "left" ? { left: 0 } : align === "right" ? { right: 0 } : { left: "50%", transform: "translateX(-50%)" };
  const handleDragStart = (e) => { e.dataTransfer.setData("text/plain", baseKey); e.dataTransfer.effectAllowed = "move"; };
  const handleDragOver = (e) => { if (onDropRunner) { e.preventDefault(); setDragOver(true); } };
  const handleDragLeave = () => setDragOver(false);
  const handleDrop = (e) => {
    e.preventDefault(); setDragOver(false);
    const fromKey = e.dataTransfer.getData("text/plain");
    if (fromKey && fromKey !== baseKey && onDropRunner) onDropRunner(fromKey, baseKey);
  };
  return (
    <div ref={containerRef} style={{ position: "absolute", ...style, zIndex: editing ? 500 : 2 }}
      onDragOver={handleDragOver} onDragLeave={handleDragLeave} onDrop={handleDrop}>
      {filled ? (
        <div draggable={!!onDropRunner} onDragStart={handleDragStart} onClick={() => setEditing(e => !e)} title={player && onPinchRun ? "클릭해서 대주자 교체" : undefined} style={{
          cursor: onDropRunner ? "grab" : "pointer", background: "var(--accent)", color: "#fff", borderRadius: 8, padding: "3px 7px",
          fontSize: 10.5, minWidth: 46, maxWidth: 72, textAlign: "center", boxShadow: dragOver ? "0 0 0 2px var(--accent)" : "0 2px 6px rgba(27,100,218,0.35)", position: "relative"
        }}>
          <div style={{ fontWeight: 600, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>{player ? player.name.split(",")[0] : pos}</div>
          {player && <div className="mono" style={{ fontSize: 9, opacity: 0.85 }}>{speedFmt(SPRINT_SPEED[rawId(player)])}</div>}
          <button onClick={(e) => { e.stopPropagation(); onSet(false, null); setEditing(false); }}
            style={{ position: "absolute", top: -7, right: -7, width: 15, height: 15, borderRadius: "50%", background: "#fff", border: "1px solid var(--accent)", color: "var(--accent)", fontSize: 9, lineHeight: 1, cursor: "pointer", padding: 0 }}>×</button>
        </div>
      ) : (
        <div onClick={() => setEditing(true)} style={{
          cursor: "pointer", width: 34, height: 34, borderRadius: 8, border: "2px dashed " + (dragOver ? "var(--accent)" : "#B7C0C9"),
          background: dragOver ? "var(--accent-bg)" : "#FFFFFF", display: "flex", alignItems: "center", justifyContent: "center", color: "#B7C0C9", fontSize: 15
        }}>+</div>
      )}
      {editing && filled && player && onPinchRun && (
        <div className="card" style={{ position: "absolute", top: "115%", ...popoverPos, width: 200, padding: 8 }}>
          <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginBottom: 4 }}>{pos} 대주자 교체</div>
          {(benchPool || []).length === 0 ? (
            <div style={{ fontSize: 10.5, color: "var(--text-faint)" }}>벤치에 선수가 없습니다</div>
          ) : (
            <div style={{ maxHeight: 180, overflowY: "auto" }} className="scrollhide">
              {benchPool.map(p => (
                <div key={p.id} className="pick-row" onClick={() => { onPinchRun(baseKey, p); setEditing(false); }}
                  style={{ padding: "6px 8px", fontSize: 11.5, cursor: "pointer", borderRadius: 4, display: "flex", justifyContent: "space-between" }}>
                  <span>{p.name.split(",")[0]}</span>
                  <span className="mono" style={{ color: "var(--text-faint)" }}>{speedFmt(SPRINT_SPEED[rawId(p)])}</span>
                </div>
              ))}
            </div>
          )}
          <button onClick={() => setEditing(false)} style={{ marginTop: 6, fontSize: 10.5, color: "var(--text-faint)", background: "none", border: "none", cursor: "pointer", padding: 0 }}>닫기</button>
        </div>
      )}
      {editing && !filled && (
        <div className="card" style={{ position: "absolute", top: "115%", ...popoverPos, width: 200, padding: 8 }}>
          {searchable && (() => {
            const options = (pool || []).filter(p => !excludeIds.includes(p.id));
            return options.length === 0 ? (
              <div style={{ fontSize: 10.5, color: "var(--text-faint)" }}>선택 가능한 선수가 없습니다 (타석 중이거나 이미 주자로 나가 있음)</div>
            ) : (
              <div style={{ maxHeight: 180, overflowY: "auto" }} className="scrollhide">
                {options.map(p => (
                  <div key={p.id} className="pick-row" onClick={() => { onSet(true, p); setEditing(false); }}
                    style={{ padding: "6px 8px", fontSize: 11.5, cursor: "pointer", borderRadius: 4, display: "flex", justifyContent: "space-between" }}>
                    <span>{p.name.split(",")[0]}</span>
                    <span className="mono" style={{ color: "var(--text-faint)" }}>{speedFmt(SPRINT_SPEED[rawId(p)])}</span>
                  </div>
                ))}
              </div>
            );
          })()}
          <button onClick={() => setEditing(false)} style={{ marginTop: 6, fontSize: 10.5, color: "var(--text-faint)", background: "none", border: "none", cursor: "pointer", padding: 0 }}>닫기</button>
        </div>
      )}
    </div>
  );
}
function BaseDiamond({ sit, setSit, lockTeam, pool, excludeIds = [], benchPool, onPinchRun }) {
  const setBase = (key, playerKey) => (occ, player) => setSit(s => ({ ...s, [key]: occ, ...(playerKey ? { [playerKey]: player } : {}) }));
  const BASE_META = { first: { occKey: "first", playerKey: "runner1" }, second: { occKey: "second", playerKey: "runner2" }, third: { occKey: "third", playerKey: "runner3" } };
  const moveRunner = (fromKey, toKey) => {
    setSit(s => {
      const fm = BASE_META[fromKey], tm = BASE_META[toKey];
      return { ...s, [fm.occKey]: s[tm.occKey], [fm.playerKey]: s[tm.playerKey], [tm.occKey]: s[fm.occKey], [tm.playerKey]: s[fm.playerKey] };
    });
  };
  return (
    <div style={{ position: "relative", width: 190, height: 156, margin: "0 auto" }}>
      <div style={{ position: "absolute", top: 50, left: "50%", width: 92, height: 92, background: "#FBFCFD", border: "1.5px solid #D9DEE3", transform: "translate(-50%, 0) rotate(45deg)", borderRadius: 6 }} />
      <div style={{ position: "absolute", top: 140, left: "50%", width: 14, height: 14, background: "#FFFFFF", border: "1.5px solid #D9DEE3", transform: "translate(-50%, 0) rotate(45deg)", borderRadius: 2 }} />
      <BaseSlot pos="2루" baseKey="second" occupied={sit.second} player={sit.runner2} searchable lockTeam={lockTeam} pool={pool} excludeIds={excludeIds} align="center" onDropRunner={moveRunner} benchPool={benchPool} onPinchRun={onPinchRun}
        onSet={setBase("second", "runner2")} style={{ top: 0, left: "50%", transform: "translate(-50%, 0)" }} />
      <BaseSlot pos="1루" baseKey="first" occupied={sit.first} player={sit.runner1} searchable lockTeam={lockTeam} pool={pool} excludeIds={excludeIds} align="right" onDropRunner={moveRunner} benchPool={benchPool} onPinchRun={onPinchRun}
        onSet={setBase("first", "runner1")} style={{ top: 62, right: 4 }} />
      <BaseSlot pos="3루" baseKey="third" occupied={sit.third} player={sit.runner3} searchable lockTeam={lockTeam} pool={pool} excludeIds={excludeIds} align="left" onDropRunner={moveRunner} benchPool={benchPool} onPinchRun={onPinchRun}
        onSet={setBase("third", "runner3")} style={{ top: 62, left: 4 }} />
    </div>
  );
}

/* ============================= 팀 / 라인업 구성 ============================= */
function LineupBuilder({ title, team, order, setOrder, showRoster, bench, setBench, starter, setStarter, bullpen, setBullpen, oppStarter = null, history = [], removedIds = new Set(), onReset, benchUnknown = [], bullpenUnknown = [] }) {
  const [showSuggestion, setShowSuggestion] = useState(false);
  const [confirmingReset, setConfirmingReset] = useState(false);
  if (!team) {
    return <div className="card" style={{ padding: 16, textAlign: "center", color: "var(--text-faint)", fontSize: 13 }}>{title}: 팀을 먼저 선택하세요</div>;
  }
  const oppThrows = oppStarter?.throws || null;
  const suggestion = showRoster ? battingOrderSuggestion(order, oppThrows) : null;
  const applySuggestion = () => { if (suggestion) setOrder(suggestion.map(s => ({ pos: s.pos, player: s.player }))); };
  const setSlot = (i, patch) => setOrder(o => o.map((s, idx) => idx === i ? { ...s, ...patch } : s));
  const addBench = p => setBench(b => [...b, p]);
  const handleAutoFill = () => {
    const result = autoLineup(team, oppThrows);
    if (!result) return;
    setOrder(result.order);
    const staff = autoStaff(team);
    setStarter(staff.starter);
    if (showRoster) {
      const benchCandidates = BATTERS.filter(p => p.team === team && !result.usedIds.includes(p.id))
        .sort((a, b) => (overallRate(b) ?? 0) - (overallRate(a) ?? 0)).slice(0, 4);
      setBench(benchCandidates);
      setBullpen(staff.bullpen.map(p => ({ player: p, fatigued: null, consec: 0 })));
    }
  };
  const removeBench = id => setBench(b => b.filter(p => p.id !== id));
  const addBullpen = p => setBullpen(b => [...b, { player: p, fatigued: null, consec: 0 }]);
  const removeBullpen = id => setBullpen(b => b.filter(c => c.player.id !== id));
  const usedIds = order.map(s => s.player?.id).filter(Boolean);
  const otherPositions = (idx) => order.filter((_, i) => i !== idx).map(s => s.pos).filter(Boolean);
  const mismatches = positionMismatches(order);
  return (
    <div className="card" style={{ padding: 16 }}>
      <div className="headline" style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 10, letterSpacing: "0.03em" }}>{title} <span style={{ color: "var(--accent)" }}>{team}</span></div>
      <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
        <button onClick={handleAutoFill} className="tab-btn"
          style={{ flex: 1, padding: "8px 0", borderRadius: 8, fontSize: 12.5, fontWeight: 600, border: "1px solid var(--accent-border)", background: "var(--accent-bg)", color: "var(--accent)", cursor: "pointer" }}>
          추천 라인업으로 자동 구성
        </button>
        {onReset && !confirmingReset && (
          <button onClick={() => setConfirmingReset(true)} className="tab-btn"
            style={{ padding: "8px 12px", borderRadius: 8, fontSize: 12.5, border: "1px solid #D1D6DB", background: "#FFFFFF", color: "var(--text-dim)", cursor: "pointer" }}>
            초기화
          </button>
        )}
        {onReset && confirmingReset && (
          <>
            <button onClick={() => { onReset(); setConfirmingReset(false); }} className="tab-btn"
              style={{ padding: "8px 10px", borderRadius: 8, fontSize: 12, border: "1px solid var(--bad)", background: "var(--bad-bg)", color: "var(--bad)", cursor: "pointer", whiteSpace: "nowrap" }}>
              초기화(경기도 초기화됨)
            </button>
            <button onClick={() => setConfirmingReset(false)} className="tab-btn"
              style={{ padding: "8px 10px", borderRadius: 8, fontSize: 12, border: "1px solid #D1D6DB", background: "#FFFFFF", color: "var(--text-dim)", cursor: "pointer" }}>
              취소
            </button>
          </>
        )}
      </div>
      {mismatches.length > 0 && (
        <div style={{ background: "var(--bad-bg)", border: "1px solid #F3B4B0", borderRadius: 8, padding: "8px 10px", marginBottom: 10, fontSize: 11.5, color: "var(--bad)" }}>
          ⚠ 포지션 소화 기록 없음: {mismatches.map(m => `${m.player.name.split(",")[0]}(${m.pos})`).join(", ")}
        </div>
      )}
      <div style={{ display: "flex", flexDirection: "column", gap: 5, marginBottom: 12 }}>
        {order.map((slot, i) => {
          const slotHistory = history.filter(h => h.team === team && h.slotIndex === i);
          return (
            <div key={i}>
              <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                <span className="mono" style={{ width: 14, fontSize: 10.5, color: "var(--text-faint)" }}>{i + 1}</span>
                <select value={slot.pos || ""} onChange={e => setSlot(i, { pos: e.target.value || null })} style={{ width: 58, flexShrink: 0, fontSize: 11.5, padding: "5px 4px" }}>
                  <option value="">포지션</option>
                  {LINEUP_POS.filter(p => p === slot.pos || !otherPositions(i).includes(p)).map(p => <option key={p} value={p}>{p}</option>)}
                </select>
                <div style={{ flex: 1 }}>
                  {!slot.player && slot.unknown ? (
                    <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", background: "var(--bad-bg)", border: "1px solid #F3B4B0", borderRadius: 8, padding: "7px 10px" }}>
                      <span style={{ fontSize: 13 }}>{slot.unknown.name} <span style={{ color: "var(--bad)", fontSize: 12, fontWeight: 600 }}>· 데이터 없음</span></span>
                      <button onClick={() => setSlot(i, { unknown: null })} title="지우고 직접 선택" style={{ background: "none", border: "none", color: "var(--text-faint)", cursor: "pointer", padding: 2 }}><X size={13} /></button>
                    </div>
                  ) : (
                  <PlayerSlot pool={BATTERS} value={slot.player} onChange={p => setSlot(i, { player: p })} statLabel="xwOBA" lockTeam={team}
                    excludeIds={[...usedIds.filter(id => id !== slot.player?.id), ...Array.from(removedIds)]} compact />
                  )}
                </div>
              </div>
              {slotHistory.length > 0 && (
                <div style={{ fontSize: 9.5, color: "var(--text-faint)", marginLeft: 20, marginTop: 2 }}>
                  {slotHistory.map((h, hi) => (
                    <span key={hi}>{h.inning}회{h.half === "top" ? "초" : "말"} {h.type}: {h.outName} → {h.inName}{hi < slotHistory.length - 1 ? " · " : ""}</span>
                  ))}
                </div>
              )}
            </div>
          );
        })}
      </div>
      {showRoster && (
        <div style={{ marginBottom: 12 }}>
          <button onClick={() => setShowSuggestion(v => !v)} className="tab-btn"
            style={{ fontSize: 11, color: "var(--accent)", background: "none", border: "none", cursor: "pointer", padding: 0 }}>
            {showSuggestion ? "타순 추천 닫기" : "타순 추천 보기"}
          </button>
          {showSuggestion && (
            suggestion ? (
              <div className="card" style={{ padding: 10, marginTop: 6, background: "#F8F9FA" }}>
                <ol style={{ margin: 0, paddingLeft: 18, fontSize: 11.5, color: "var(--text-dim)" }}>
                  {suggestion.map(s => <li key={s.player.id}>{s.player.name} ({s.pos || "-"})</li>)}
                </ol>
                <button onClick={applySuggestion} className="tab-btn"
                  style={{ fontSize: 11, color: "var(--accent)", background: "var(--accent-bg)", border: "none", borderRadius: 6, padding: "4px 8px", cursor: "pointer" }}>이 순서로 적용</button>
              </div>
            ) : <div style={{ fontSize: 11, color: "var(--text-faint)", marginTop: 4 }}>9자리를 모두 채우면 추천이 표시됩니다</div>
          )}
        </div>
      )}
      {showRoster && (
        <>
          <div style={{ fontSize: 11, color: "var(--text-faint)", marginBottom: 4 }}>벤치</div>
          {(bench.length > 0 || benchUnknown.length > 0) && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 6 }}>
              {bench.map(p => (
                <span key={p.id} className="pill" style={{ background: "#F1F3F5", color: "var(--text-dim)" }}>{p.name.split(",")[0]}
                  <button onClick={() => removeBench(p.id)} style={{ background: "none", border: "none", cursor: "pointer", color: "var(--text-faint)", padding: 0, marginLeft: 2 }}>×</button>
                </span>
              ))}
              {benchUnknown.map(u => (
                <span key={"u" + u.id} className="pill" title="앱 데이터에 없는 선수라 추천에는 쓰이지 않습니다" style={{ background: "#F1F3F5", color: "var(--text-faint)" }}>{u.name}{u.pos ? ` (${u.pos})` : ""} <span style={{ color: "var(--bad)", fontWeight: 600, fontSize: 10 }}>데이터 없음</span></span>
              ))}
            </div>
          )}
          <PlayerPicker pool={BATTERS} onAdd={addBench} excludeIds={[...usedIds, ...bench.map(p => p.id), ...Array.from(removedIds)]} placeholder="벤치 선수 추가" statLabel="xwOBA" team={team} multiSelect />
        </>
      )}
      <div style={{ fontSize: 11, color: "var(--text-faint)", margin: "12px 0 4px" }}>{showRoster ? "선발 투수" : "투수"}</div>
      <PlayerSlot pool={PITCHERS} value={starter} onChange={setStarter} statLabel="허용 xwOBA" lockTeam={team}
        excludeIds={[...bullpen.map(c => c.player.id), ...Array.from(removedIds)]} compact />
      {history.some(h => h.team === team && h.slotIndex === -1) && (
        <div style={{ fontSize: 9.5, color: "var(--text-faint)", marginTop: 2 }}>
          {history.filter(h => h.team === team && h.slotIndex === -1).map((h, hi, arr) => (
            <span key={hi}>{h.inning}회{h.half === "top" ? "초" : "말"} {h.type}: {h.outName} → {h.inName}{hi < arr.length - 1 ? " · " : ""}</span>
          ))}
        </div>
      )}
      {showRoster && (
        <>
          <div style={{ fontSize: 11, color: "var(--text-faint)", margin: "10px 0 4px", display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}>
            <span>불펜</span>
          </div>
          {(bullpen.length > 0 || bullpenUnknown.length > 0) && (
            <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 6 }}>
              {bullpen.map(c => (
                <span key={c.player.id} className="pill" style={{ background: "#F1F3F5", color: "var(--text-dim)", display: "inline-flex", alignItems: "center", gap: 3 }}>{c.player.name.split(",")[0]}
                  {(() => { const st = availOf(c); return st.level !== "ok" ? <span title={availTitle(st)} style={{ color: st.level === "rest" ? "var(--bad)" : "var(--text-faint)", fontWeight: 600, fontSize: 10 }}>{st.label}</span> : null; })()}
                  <button onClick={() => removeBullpen(c.player.id)} style={{ background: "none", border: "none", cursor: "pointer", color: "var(--text-faint)", padding: 0, marginLeft: 2 }}>×</button>
                </span>
              ))}
              {bullpenUnknown.map(u => (
                <span key={"u" + u.id} className="pill" title="앱 데이터에 없는 선수라 추천에는 쓰이지 않습니다" style={{ background: "#F1F3F5", color: "var(--text-faint)" }}>{u.name}{u.pos ? ` (${u.pos})` : ""} <span style={{ color: "var(--bad)", fontWeight: 600, fontSize: 10 }}>데이터 없음</span></span>
              ))}
            </div>
          )}
          <PlayerPicker pool={PITCHERS} onAdd={addBullpen} excludeIds={[starter?.id, ...bullpen.map(c => c.player.id), ...Array.from(removedIds)].filter(Boolean)} placeholder="불펜 투수 추가" statLabel="허용 xwOBA" team={team} multiSelect />
        </>
      )}
    </div>
  );
}

/* ============================= 필드 디스플레이 (수비 자동 반영) ============================= */
function useFielding(order) {
  return useMemo(() => {
    const catcher = order.find(s => s.pos === "C")?.player || null;
    const others = FIELD_POS.map(pos => ({ pos, player: order.find(s => s.pos === pos)?.player || null }));
    const factors = others.map(o => o.player ? FIELDER_DEFENSE[rawId(o.player)]?.[o.pos] : null).filter(v => v != null);
    const defenseMean = factors.length ? factors.reduce((a, b) => a + b, 0) / factors.length : 0;
    // 선수별 수비 값은 표본이 작아 노이즈가 큼(포지션당 최소 15타구) → 0.3배로 축소하고 ±0.015로 제한
    const defenseDelta = Math.max(-DEFENSE_MAX_ADJ, Math.min(DEFENSE_MAX_ADJ, defenseMean * DEFENSE_SHRINK));
    const fielderFactors = {};
    others.forEach(o => { const f = o.player ? FIELDER_DEFENSE[rawId(o.player)]?.[o.pos] : null; if (f != null) fielderFactors[o.pos] = f; });
    return { catcher, others, defenseDelta, fielderFactors, catcherId: catcher ? rawId(catcher) : null };
  }, [order]);
}
function PosTag({ label, name, style, tone = "faint" }) {
  const toneStyle = tone === "accent"
    ? { background: "var(--accent-bg)", color: "var(--accent)" }
    : tone === "dim"
      ? { background: "#F1F3F5", color: "var(--text-dim)" }
      : { background: "#F5F6F8", color: "var(--text-faint)" };
  return (
    <div style={{ position: "absolute", transform: "translate(-50%, -50%)", zIndex: 1, pointerEvents: "none", ...style }}>
      <span className="pill" style={{ ...toneStyle, fontSize: 9.5, whiteSpace: "nowrap", padding: "2px 7px" }}>
        {label} {name || "-"}
      </span>
    </div>
  );
}
// 필드 위 포지션 태그: 클릭하면 벤치 직접 교체 또는 다른 수비수와 위치 맞바꿈(+백필)을 고를 수 있고,
// 그 선수가 실제로 소화 못 하는 자리면 빨간색 경고로 표시됩니다.
function DefenseChangeTag({ pos, label, player, style, canEdit, warn, myBench, order, onDefenseSub, onReposition, onSwapPositions }) {
  const [open, setOpen] = useState(false);
  const [dragOver, setDragOver] = useState(false);
  const containerRef = useRef(null);
  useEffect(() => {
    function handleOutside(e) { if (containerRef.current && !containerRef.current.contains(e.target)) setOpen(false); }
    document.addEventListener("mousedown", handleOutside);
    return () => document.removeEventListener("mousedown", handleOutside);
  }, []);
  const benchOptions = canEdit ? myBench.filter(p => fielderPositions(p).includes(pos)) : [];
  const teammateOptions = canEdit ? order.filter(s => s.player && s.pos && s.pos !== pos && fielderPositions(s.player).includes(pos)) : [];
  const toneStyle = warn ? { background: "var(--bad-bg)", color: "var(--bad)" } : { background: dragOver ? "var(--accent-bg)" : "#F5F6F8", color: dragOver ? "var(--accent)" : "var(--text-faint)" };
  const handleDragStart = (e) => { e.dataTransfer.setData("text/plain", pos); e.dataTransfer.effectAllowed = "move"; };
  const handleDragOver = (e) => { if (canEdit && player && onSwapPositions) { e.preventDefault(); setDragOver(true); } };
  const handleDragLeave = () => setDragOver(false);
  const handleDrop = (e) => {
    e.preventDefault(); setDragOver(false);
    const fromPos = e.dataTransfer.getData("text/plain");
    if (fromPos && fromPos !== pos && onSwapPositions) onSwapPositions(fromPos, pos);
  };
  return (
    <div ref={containerRef} style={{ position: "absolute", ...style, zIndex: open ? 200 : 1 }}
      onDragOver={handleDragOver} onDragLeave={handleDragLeave} onDrop={handleDrop}>
      <div draggable={canEdit && !!player} onDragStart={handleDragStart}
        onClick={() => canEdit && setOpen(v => !v)} style={{ transform: "translate(-50%, -50%)", cursor: canEdit ? (player ? "grab" : "pointer") : "default" }}>
        <span className="pill" style={{ ...toneStyle, fontSize: 9.5, whiteSpace: "nowrap", padding: "2px 7px" }}>
          {warn ? "⚠ " : ""}{label} {player ? player.name.split(",")[0] : "-"}
        </span>
      </div>
      {open && (
        <div className="card" style={{ position: "absolute", top: "120%", left: "50%", transform: "translateX(-50%)", width: 190, padding: 8, textAlign: "left" }}>
          {benchOptions.length === 0 && teammateOptions.length === 0 && (
            <div style={{ fontSize: 10.5, color: "var(--text-faint)" }}>가능한 교체 후보가 없습니다</div>
          )}
          {benchOptions.length > 0 && <div style={{ fontSize: 9.5, color: "var(--text-faint)", marginBottom: 2 }}>벤치에서 교체</div>}
          {benchOptions.map(p => (
            <div key={p.id} className="pick-row" onClick={() => { onDefenseSub(pos, p); setOpen(false); }}
              style={{ padding: "5px 6px", fontSize: 11, cursor: "pointer", borderRadius: 4 }}>{p.name.split(",")[0]}</div>
          ))}
          {teammateOptions.length > 0 && <div style={{ fontSize: 9.5, color: "var(--text-faint)", margin: "6px 0 2px" }}>다른 수비수와 위치 변경(벤치로 자동 백필) — 태그를 직접 드래그해도 됩니다</div>}
          {teammateOptions.map(s => (
            <div key={s.pos} className="pick-row" onClick={() => { onReposition(s.pos, pos); setOpen(false); }}
              style={{ padding: "5px 6px", fontSize: 11, cursor: "pointer", borderRadius: 4 }}>{s.pos} {s.player.name.split(",")[0]}</div>
          ))}
        </div>
      )}
    </div>
  );
}
function FieldDisplay({ sit, setSit, battingTeam, battingOrder, fielding, currentPitcher, currentBatter, mode, fieldingOrder, fieldingBench, battingBench, onDefenseSub, onReposition, onPinchRun, onSwapPositions, onPickoff, onBalk }) {
  const shortName = (p) => p ? p.name.split(",")[0] : null;
  const posMap = Object.fromEntries(fielding.others.map(o => [o.pos, o.player]));
  const canEditDefense = true; // 지금 수비 중인 팀(우리 또는 상대) 라인업을 직접 바꿀 수 있음
  const mismatchPositions = new Set(positionMismatches(fieldingOrder).map(m => m.pos));
  const runnerPool = (battingOrder || []).map(s => s.player).filter(Boolean); // 주자는 지금 타순에 있는 선수 중에서만 선택 가능
  const runnerExcludeIds = [currentBatter?.id, sit.runner1?.id, sit.runner2?.id, sit.runner3?.id].filter(Boolean); // 타석 중이거나 이미 주자인 선수는 제외
  return (
    <div className="card" style={{ padding: 16 }}>
      <div className="headline" style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 10 }}>필드 상황</div>
      <div style={{ position: "relative", width: "100%", maxWidth: 228, height: 352, margin: "0 auto" }}>
        {/* 외야 */}
        <DefenseChangeTag pos="CF" label="CF" player={posMap["CF"]} style={{ top: 18, left: "50%" }} canEdit={canEditDefense} warn={mismatchPositions.has("CF")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        <DefenseChangeTag pos="LF" label="LF" player={posMap["LF"]} style={{ top: 55, left: "12%" }} canEdit={canEditDefense} warn={mismatchPositions.has("LF")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        <DefenseChangeTag pos="RF" label="RF" player={posMap["RF"]} style={{ top: 55, left: "88%" }} canEdit={canEditDefense} warn={mismatchPositions.has("RF")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        {/* 내야 (베이스 뒤쪽으로 살짝 벌려 배치) */}
        <DefenseChangeTag pos="SS" label="SS" player={posMap["SS"]} style={{ top: 108, left: "30%" }} canEdit={canEditDefense} warn={mismatchPositions.has("SS")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        <DefenseChangeTag pos="2B" label="2B" player={posMap["2B"]} style={{ top: 108, left: "70%" }} canEdit={canEditDefense} warn={mismatchPositions.has("2B")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        <DefenseChangeTag pos="3B" label="3B" player={posMap["3B"]} style={{ top: 150, left: "6%" }} canEdit={canEditDefense} warn={mismatchPositions.has("3B")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        <DefenseChangeTag pos="1B" label="1B" player={posMap["1B"]} style={{ top: 150, left: "94%" }} canEdit={canEditDefense} warn={mismatchPositions.has("1B")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        {/* 베이스(주자 배치) 다이아몬드 */}
        <div style={{ position: "absolute", top: 130, left: "50%", transform: "translateX(-50%)", zIndex: 50 }}>
          <BaseDiamond sit={sit} setSit={setSit} lockTeam={battingTeam} pool={runnerPool} excludeIds={runnerExcludeIds} benchPool={battingBench} onPinchRun={onPinchRun} />
        </div>
        {/* 투수: 홈과 2루 사이 마운드 위치 */}
        <PosTag label="P" name={shortName(currentPitcher)} tone="accent" style={{ top: 212, left: "50%" }} />
        {/* 포수: 홈 뒤 */}
        <DefenseChangeTag pos="C" label="C" player={fielding.catcher} style={{ top: 300, left: "50%" }} canEdit={canEditDefense} warn={mismatchPositions.has("C")} myBench={fieldingBench} order={fieldingOrder} onDefenseSub={onDefenseSub} onReposition={onReposition} onSwapPositions={onSwapPositions} />
        {/* 포수 바로 아래: 도루 저지율 */}
        {(() => {
          const cc = fielding.catcher ? CATCHER_CS.catchers[rawId(fielding.catcher)] : null;
          if (!cc) return null;
          return (
            <div style={{ position: "absolute", top: 318, left: "50%", transform: "translateX(-50%)", whiteSpace: "nowrap", textAlign: "center", fontSize: 10, color: "var(--text-faint)", pointerEvents: "none" }}>
              도루 저지율 <span className="mono" style={{ color: "var(--text-dim)" }}>{(cc.csPct * 100).toFixed(1)}%</span> · 리그 평균 {(CATCHER_CS.leagueAvgCs * 100).toFixed(1)}% · 시도 {cc.attempts}회{cc.attempts < 50 ? " (표본 적음)" : ""}
              {cc.popTime != null && (
                <div>
                  팝타임 <span className="mono" style={{ color: "var(--text-dim)" }}>{cc.popTime.toFixed(2)}초</span>
                  {LEAGUE_POP_TIME != null && <> · 리그 평균 {LEAGUE_POP_TIME.toFixed(2)}초</>}
                </div>
              )}
            </div>
          );
        })()}
      </div>
      {(sit.first || sit.second || sit.third) && (() => {
        const btn = { fontSize: 10, padding: "3px 7px", borderRadius: 6, border: "1px solid #D1D6DB", background: "#FFFFFF", cursor: "pointer" };
        const row = { display: "flex", flexWrap: "wrap", gap: 6, justifyContent: "center", marginTop: 6 };
        return (
          <>
            {/* 1줄: 견제 아웃 (주자가 있는 베이스만) */}
            <div style={row}>
              {[["first", "1루"], ["second", "2루"], ["third", "3루"]].filter(([k]) => sit[k]).map(([k, l]) => (
                <button key={k} onClick={() => onPickoff(k)} className="tab-btn" style={{ ...btn, color: "var(--bad)" }}>{l} 견제 아웃</button>
              ))}
            </div>
            {/* 2줄: 보크 / 3줄: 폭투 */}
            {onBalk && ["보크", "폭투"].map(label => (
              <div key={label} style={row}>
                <button onClick={onBalk} className="tab-btn" style={{ ...btn, color: "var(--text-dim)" }}>{label} (주자 한 베이스씩 진루)</button>
              </div>
            ))}
          </>
        );
      })()}
    </div>
  );
}

/* ============================= 경기 상황 바 ============================= */
function GameSituationBar({ sit, setSit, myTeam, oppTeam, onThirdOut }) {
  const upd = (k, v) => setSit(s => ({ ...s, [k]: v, ...((k === "inning" || k === "half") ? { halfPA: null } : {}) }));
  const clickOut = (i) => {
    const next = sit.outs > i ? i : i + 1;
    if (next >= 3) onThirdOut ? onThirdOut() : upd("outs", 0);
    else upd("outs", next);
  };
  return (
    <div className="card" style={{ padding: 16 }}>
      <div className="headline" style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 12, letterSpacing: "0.04em" }}>경기 상황</div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
          <StepBtn onClick={() => upd("inning", Math.max(1, sit.inning - 1))}>−</StepBtn>
          <span className="mono headline" style={{ fontSize: 19, minWidth: 40, textAlign: "center" }}>{sit.inning}회</span>
          <StepBtn onClick={() => upd("inning", Math.min(12, sit.inning + 1))}>+</StepBtn>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
          {[0, 1, 2].map(i => (
            <div key={i} onClick={() => clickOut(i)} title="아웃 카운트"
              style={{ width: 13, height: 13, borderRadius: "50%", cursor: "pointer", background: sit.outs > i ? "var(--bad)" : "#E5E8EB" }} />
          ))}
          <span style={{ fontSize: 11, color: "var(--text-faint)", marginLeft: 2 }}>OUT</span>
        </div>
      </div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 14, background: "#F8F9FA", borderRadius: 10, padding: "10px 8px", marginBottom: 14 }}>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
          <span style={{ fontSize: 10, color: "var(--text-faint)" }}>우리</span>
          <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <StepBtn onClick={() => upd("scoreUs", Math.max(0, sit.scoreUs - 1))}>−</StepBtn>
            <span className="mono headline" style={{ fontSize: 24, minWidth: 26, textAlign: "center" }}>{sit.scoreUs}</span>
            <StepBtn onClick={() => upd("scoreUs", sit.scoreUs + 1)}>+</StepBtn>
          </div>
        </div>
        <span className="mono" style={{ fontSize: 16, color: "var(--text-faint)" }}>:</span>
        <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 4 }}>
          <span style={{ fontSize: 10, color: "var(--text-faint)" }}>상대</span>
          <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
            <StepBtn onClick={() => upd("scoreThem", Math.max(0, sit.scoreThem - 1))}>−</StepBtn>
            <span className="mono headline" style={{ fontSize: 24, minWidth: 26, textAlign: "center" }}>{sit.scoreThem}</span>
            <StepBtn onClick={() => upd("scoreThem", sit.scoreThem + 1)}>+</StepBtn>
          </div>
        </div>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
        <div>
          <label style={{ fontSize: 11, color: "var(--text-faint)", display: "block", marginBottom: 4 }}>구장(홈팀)</label>
          <select value={sit.park || ""} onChange={e => upd("park", e.target.value || null)} style={{ width: "100%" }}>
            <option value="">미정</option>
            {[myTeam, oppTeam].filter(Boolean).map(t => (
              <option key={t} value={t}>{t}{t === myTeam ? " (우리 홈)" : " (상대 홈)"}</option>
            ))}
          </select>
        </div>
        <div>
          <label style={{ fontSize: 11, color: "var(--text-faint)", display: "block", marginBottom: 4 }}>이닝 초/말</label>
          <select value={sit.half || "top"} onChange={e => upd("half", e.target.value)} style={{ width: "100%" }}>
            <option value="top">초</option>
            <option value="bottom">말</option>
          </select>
        </div>
      </div>
    </div>
  );
}
function LeverageMeter({ sit, mode, atBatBatter, leagueAvg, batterSlot }) {
  const lv = leverage(sit, mode);
  const filledPips = lv.rank;   // 매우 낮음 1칸 ~ 매우 높음 5칸
  return (
    <div className="card" style={{ padding: "10px 14px", display: "flex", alignItems: "center", justifyContent: "space-between" }}>
      <span style={{ fontSize: 13, color: "var(--text-dim)" }}>상황 중요도</span>
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <div style={{ display: "flex", gap: 3 }}>
          {[0, 1, 2, 3, 4].map(i => (<div key={i} style={{ width: 7, height: 14, borderRadius: 2, background: i < filledPips ? lv.color : "#E5E8EB" }} />))}
        </div>
        <span className="mono" style={{ fontSize: 13, fontWeight: 700, color: lv.color }}>{lv.level}</span>
        <span className="mono" style={{ fontSize: 11, color: "var(--text-faint)" }} title="Leverage Index (평균 상황 = 1.0)">LI {lv.li.toFixed(1)}</span>
      </div>
    </div>
  );
}

/* ============================= 매칭 카드 + 후보 비교 ============================= */
// 불펜 가용성 배지: 기준일 직전까지의 등판 기록으로 계산한 가용/주의/휴식 권장
const AVAIL_TONE = { ok: "good", caution: "neutral", rest: "bad" };
const availOf = (c) => bullpenStatus(REST_EFFECTS, c?.consec || 0);
function availTitle(st) {
  if (!st) return "";
  const eff = st.eff.map(e => `${e.name}: 같은 구간 구원 투수 평균 허용 xwOBA ${e.dx >= 0 ? "+" : "−"}${Math.abs(e.dx).toFixed(3)}${e.dv != null ? `, 구속 ${e.dv >= 0 ? "+" : "−"}${Math.abs(e.dv).toFixed(1)}mph` : ""}`);
  const pct = st.share != null ? (st.share * 100 >= 1 ? (st.share * 100).toFixed(1) : st.share * 100 >= 0.1 ? (st.share * 100).toFixed(2) : (st.share * 100).toFixed(3)) : null;
  const note = st.level === "rest" && pct ? [`리그 데이터에서 이 구간은 구원 타석의 ${pct}%뿐인 드문 구간이라 교체 후보에서 제외 (성적 저하가 확인된 것은 아님)`]
    : st.level !== "ok" && !eff.length ? [`리그 데이터에서 이 구간의 성적 저하는 뚜렷하지 않음${pct ? ` · 구원 타석의 ${pct}%로 드문 편` : ""} (경험칙 기준 표시)`] : [];
  return [st.text, ...eff, ...note].join("\n");
}
function AvailBadge({ st }) {
  if (!st) return null;
  return <span title={availTitle(st)}><Badge tone={AVAIL_TONE[st.level]}>{st.label}</Badge></span>;
}
function PitcherChangeBar({ bullpen, onChangePitcher, label = "투수 교체" }) {
  const [open, setOpen] = useState(false);
  if (!open) {
    return (
      <button onClick={() => setOpen(true)} className="tab-btn"
        style={{ width: "100%", padding: "8px 0", borderRadius: 8, fontSize: 12.5, border: "1px solid #D1D6DB", background: "#FFFFFF", color: "var(--text-dim)", cursor: "pointer" }}>
        {label}
      </button>
    );
  }
  return (
    <div className="card" style={{ padding: 12 }}>
      <div style={{ fontSize: 11.5, color: "var(--text-dim)", marginBottom: 6 }}>새로 올릴 불펜 투수 선택</div>
      {bullpen.length === 0 ? (
        <div style={{ fontSize: 11, color: "var(--text-faint)" }}>불펜에 투수가 없습니다</div>
      ) : (
        <div style={{ maxHeight: 220, overflowY: "auto" }} className="scrollhide">
          {bullpen.map(c => (
            <div key={c.player.id} className="pick-row" onClick={() => { onChangePitcher(c.player); setOpen(false); }}
              style={{ padding: "7px 8px", fontSize: 12, cursor: "pointer", borderRadius: 4, display: "flex", justifyContent: "space-between" }}>
              <span>{c.player.name} <span style={{ color: "var(--text-faint)", fontSize: 11 }}>({playerTag(c.player)})</span> <AvailBadge st={availOf(c)} /></span>
              <span className="mono" style={{ color: "var(--text-faint)" }}>허용 xwOBA {fmt(overallRate(c.player))}</span>
            </div>
          ))}
        </div>
      )}
      <button onClick={() => setOpen(false)} style={{ marginTop: 6, fontSize: 10.5, color: "var(--text-faint)", background: "none", border: "none", cursor: "pointer", padding: 0 }}>취소</button>
    </div>
  );
}
function PinchHitBar({ myBench, onPinchHit, label = "대타 기용" }) {
  const [open, setOpen] = useState(false);
  if (!open) {
    return (
      <button onClick={() => setOpen(true)} className="tab-btn"
        style={{ width: "100%", padding: "8px 0", borderRadius: 8, fontSize: 12.5, border: "1px solid #D1D6DB", background: "#FFFFFF", color: "var(--text-dim)", cursor: "pointer" }}>
        {label}
      </button>
    );
  }
  return (
    <div className="card" style={{ padding: 12 }}>
      <div style={{ fontSize: 11.5, color: "var(--text-dim)", marginBottom: 6 }}>대타로 내보낼 벤치 선수 선택</div>
      {myBench.length === 0 ? (
        <div style={{ fontSize: 11, color: "var(--text-faint)" }}>벤치에 선수가 없습니다</div>
      ) : (
        <div style={{ maxHeight: 220, overflowY: "auto" }} className="scrollhide">
          {myBench.map(p => (
            <div key={p.id} className="pick-row" onClick={() => { onPinchHit(p); setOpen(false); }}
              style={{ padding: "7px 8px", fontSize: 12, cursor: "pointer", borderRadius: 4, display: "flex", justifyContent: "space-between" }}>
              <span>{p.name} <span style={{ color: "var(--text-faint)", fontSize: 11 }}>({playerTag(p)})</span></span>
              <span className="mono" style={{ color: "var(--text-faint)" }}>xwOBA {fmt(overallRate(p))}</span>
            </div>
          ))}
        </div>
      )}
      <button onClick={() => setOpen(false)} style={{ marginTop: 6, fontSize: 10.5, color: "var(--text-faint)", background: "none", border: "none", cursor: "pointer", padding: 0 }}>취소</button>
    </div>
  );
}
const BASE_DEST_OPTIONS = {
  first: [["first", "그대로 1루"], ["second", "2루로 진루"], ["third", "3루로 진루"], ["home", "홈인(득점)"], ["out", "아웃"]],
  second: [["second", "그대로 2루"], ["third", "3루로 진루"], ["home", "홈인(득점)"], ["out", "아웃"]],
  third: [["third", "그대로 3루"], ["home", "홈인(득점)"], ["out", "아웃"]],
};
// 타자 본인의 주루도 기록(안타/삼진 등)과 별개로 조정 가능 — 예: 1루타인데 실책으로 2루까지, 삼진인데 낫아웃으로 출루 등
const BATTER_DEST_OPTIONS = [["out", "아웃"], ["first", "1루"], ["second", "2루"], ["third", "3루"], ["home", "홈인(득점)"]];
function TodayLogPanel({ player, todayLog, setTodayLog, role, onConfirmPlay, pendingOutcome, onStageOutcome, pendingFates, setPendingFates, sit, onAdvance, onUndo, canUndo, currentPitcher, pitchCountLog, pendingPitchCount, setPendingPitchCount, boxScore, onSteal }) {
  if (!player) return null;
  const log = todayLog[player.id] || [];
  const addEntry = (outcome) => setTodayLog(t => ({ ...t, [player.id]: [...(t[player.id] || []), { id: Date.now() + Math.random(), outcome }] }));
  const removeEntry = (id) => setTodayLog(t => ({ ...t, [player.id]: (t[player.id] || []).filter(e => e.id !== id) }));
  const isStaged = !!onConfirmPlay;
  const handleClick = (outcome) => { if (isStaged) onStageOutcome(outcome); else addEntry(outcome); };
  const pitcherTotal = currentPitcher ? (pitchCountLog?.[currentPitcher.id] || 0) : 0;
  const bx = boxScore?.[player.id];
  return (
    <div className="card" style={{ padding: 16 }}>
      <div className="headline" style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 8 }}>{player.name} 타석 결과 입력 ({role})</div>
      {isStaged && onSteal && (sit?.first || sit?.second) && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 8 }}>
          {sit.first && (
            <button onClick={() => onSteal("first")} disabled={sit.second} className="tab-btn"
              style={{ fontSize: 10.5, padding: "3px 7px", borderRadius: 6, border: "1px solid var(--accent-border)", background: sit.second ? "#F1F3F5" : "var(--accent-bg)", color: sit.second ? "var(--text-faint)" : "var(--accent)", cursor: sit.second ? "not-allowed" : "pointer" }}>
              지금 도루: {sit.runner1?.name?.split(",")[0]} 1→2루
            </button>
          )}
          {sit.second && (
            <button onClick={() => onSteal("second")} disabled={sit.third} className="tab-btn"
              style={{ fontSize: 10.5, padding: "3px 7px", borderRadius: 6, border: "1px solid var(--accent-border)", background: sit.third ? "#F1F3F5" : "var(--accent-bg)", color: sit.third ? "var(--text-faint)" : "var(--accent)", cursor: sit.third ? "not-allowed" : "pointer" }}>
              지금 도루: {sit.runner2?.name?.split(",")[0]} 2→3루
            </button>
          )}
        </div>
      )}
      {log.length > 0 && (
        <div style={{ display: "flex", flexWrap: "wrap", gap: 5, marginBottom: 8 }}>
          {log.map((e, i) => (
            <span key={e.id} className="pill" style={{ background: "#F1F3F5", color: "var(--text-dim)" }}>
              {i + 1}타석 {AB_OUTCOMES.find(o => o.key === e.outcome)?.label}
              <button onClick={() => removeEntry(e.id)} style={{ background: "none", border: "none", cursor: "pointer", color: "var(--text-faint)", marginLeft: 3, padding: 0 }}>×</button>
            </span>
          ))}
        </div>
      )}
      {bx && (bx.rbi > 0 || bx.runs > 0 || bx.sb > 0) && (
        <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginBottom: 8 }}>오늘 타점 {bx.rbi} · 득점 {bx.runs} · 도루 {bx.sb}</div>
      )}
      <div style={{ display: "flex", flexWrap: "wrap", gap: 5 }}>
        {AB_OUTCOMES.map(o => (
          <button key={o.key} onClick={() => handleClick(o.key)} className="tab-btn"
            style={{
              fontSize: 11, padding: "4px 8px", borderRadius: 6, cursor: "pointer",
              border: "1px solid " + (isStaged && pendingOutcome === o.key ? "var(--accent)" : "#D1D6DB"),
              background: isStaged && pendingOutcome === o.key ? "var(--accent-bg)" : "#FFFFFF",
              color: isStaged && pendingOutcome === o.key ? "var(--accent)" : "var(--text-dim)",
            }}>
            +{o.label}
          </button>
        ))}
      </div>
      {isStaged && pendingOutcome && pendingFates && (
        <div className="card" style={{ padding: 10, marginTop: 10, background: "#F8F9FA" }}>
          <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginBottom: 6 }}>주자 처리 확인·수정 (기록과 실제 주루가 다른 경우 — 낫아웃 출루, 실책 추가진루, 태그업 등 — 직접 조정 가능)</div>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11.5, marginBottom: sit?.third || sit?.second || sit?.first ? 5 : 0 }}>
            <span style={{ color: "var(--text-dim)" }}>타자 {player.name.split(",")[0]}</span>
            <select value={pendingFates.batter} onChange={e => setPendingFates(f => ({ ...f, batter: e.target.value }))} style={{ fontSize: 11, padding: "3px 4px" }}>
              {BATTER_DEST_OPTIONS.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
            </select>
          </div>
          {["third", "second", "first"].map(baseKey => {
            const runner = sit?.[baseKey === "first" ? "runner1" : baseKey === "second" ? "runner2" : "runner3"];
            if (!sit?.[baseKey] || !runner) return null;
            return (
              <div key={baseKey} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 11.5, marginBottom: 4 }}>
                <span style={{ color: "var(--text-dim)" }}>{baseKey === "first" ? "1루" : baseKey === "second" ? "2루" : "3루"} {runner.name.split(",")[0]}</span>
                <select value={pendingFates[baseKey] || baseKey} onChange={e => setPendingFates(f => ({ ...f, [baseKey]: e.target.value }))} style={{ fontSize: 11, padding: "3px 4px" }}>
                  {BASE_DEST_OPTIONS[baseKey].map(([v, label]) => <option key={v} value={v}>{label}</option>)}
                </select>
              </div>
            );
          })}
        </div>
      )}
      {isStaged && pendingOutcome && pendingFates && fateConflicts(pendingFates, sit).length > 0 && (
        <div style={{ marginTop: 8, fontSize: 11.5, color: "#C92A2A", background: "#FFF5F5", border: "1px solid #FFC9C9", borderRadius: 6, padding: "6px 8px" }}>
          ⚠ {fateConflicts(pendingFates, sit).map(b => b === "first" ? "1루" : b === "second" ? "2루" : "3루").join("·")}에 주자가 겹칩니다. 위 주자 처리를 수정해야 다음으로 넘어갈 수 있습니다.
        </div>
      )}
      {isStaged && currentPitcher && (
        <div style={{ marginTop: 10, display: "flex", alignItems: "center", gap: 8 }}>
          <label style={{ fontSize: 11, color: "var(--text-faint)", whiteSpace: "nowrap" }}>{currentPitcher.name.split(",")[0]} 이번 타석 투구수</label>
          <input type="number" min={0} placeholder="선택" value={pendingPitchCount}
            onChange={e => setPendingPitchCount(e.target.value)} style={{ width: 64 }} />
          <span style={{ fontSize: 10.5, color: "var(--text-faint)" }}>오늘 누적 {pitcherTotal}구</span>
        </div>
      )}
      {isStaged && (
        <div style={{ display: "flex", gap: 6, marginTop: 10 }}>
          <button onClick={onUndo} disabled={!canUndo} className="tab-btn"
            style={{ flex: 1, padding: "7px 0", borderRadius: 8, fontSize: 12, border: "1px solid #D1D6DB", background: "#FFFFFF", color: canUndo ? "var(--text-dim)" : "var(--text-faint)", cursor: canUndo ? "pointer" : "not-allowed" }}>
            ← 이전
          </button>
          <button onClick={onAdvance} disabled={!pendingOutcome || (pendingFates && fateConflicts(pendingFates, sit).length > 0)} className="tab-btn"
            style={{ flex: 1, padding: "7px 0", borderRadius: 8, fontSize: 12, fontWeight: 600, border: "1px solid var(--accent-border)", background: pendingOutcome ? "var(--accent-bg)" : "#F1F3F5", color: pendingOutcome ? "var(--accent)" : "var(--text-faint)", cursor: pendingOutcome ? "pointer" : "not-allowed" }}>
            다음 →
          </button>
        </div>
      )}
    </div>
  );
}
// 타자 타구 방향 비율: 인플레이 타구가 어느 수비 포지션 쪽으로 가는지 (수비 보정의 가중치로 쓰임)
const SPRAY_LAYOUT = ["LF", "CF", "RF", "3B", "SS", "2B", "1B"];
function SprayRow({ batter }) {
  const spray = BATTER_SPRAY[rawId(batter)];
  if (!spray) return null;
  const top = SPRAY_LAYOUT.reduce((m, pos) => Math.max(m, spray[pos] ?? 0), 0);
  return (
    <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid #F1F3F5" }}>
      <div style={{ fontSize: 11, color: "var(--text-faint)", marginBottom: 6, textAlign: "center" }}>
        타구 방향
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(7, 1fr)", gap: 4 }}>
        {SPRAY_LAYOUT.map((pos) => {
          const v = spray[pos] ?? 0;
          const strength = top > 0 ? v / top : 0;
          return (
            <div key={pos} style={{ textAlign: "center", padding: "6px 0", borderRadius: 6, background: `rgba(31, 95, 214, ${(0.06 + strength * 0.30).toFixed(2)})`, border: v === top ? "1px solid var(--accent)" : "1px solid transparent" }}>
              <div className="mono" style={{ fontSize: 12, fontWeight: 600, color: "var(--ink)" }}>{(v * 100).toFixed(0)}%</div>
              <div className="mono" style={{ fontSize: 10, color: "var(--text-faint)" }}>{pos}</div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
// 볼카운트 입력 + 투구 추천 카드 (계산은 pitchAdvice.js, 데이터는 data-pipeline 15~17번 산출물)
const ADVICE_DATA = {
  PITCHER_ARSENAL, PITCHER_COUNT_MIX, PITCHER_PITCH_ZONE, PITCHER_PITCH_METRICS, BATTER_PITCH_METRICS, LEAGUE_PITCH_METRICS,
  BATTER_ZONE, LEAGUE_ZONE, BATTER_PROFILE2,
};
function CountDots({ label, total, value, onChange, color }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 5 }}>
      <span className="mono" style={{ fontSize: 11, color: "var(--text-faint)", width: 12 }}>{label}</span>
      {Array.from({ length: total }, (_, i) => (
        <div key={i} onClick={() => onChange(value > i ? i : i + 1)} title={`${label} 카운트`}
          style={{ width: 14, height: 14, borderRadius: "50%", cursor: "pointer", background: value > i ? color : "#E5E8EB" }} />
      ))}
    </div>
  );
}


// 주심 이름 검색 선택 (악센트 무시, 선택하면 이름 + ✕ 로 표시)
function UmpirePicker({ list, umpId, setUmpId }) {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const ref = useRef(null);
  useEffect(() => {
    const h = (e) => { if (ref.current && !ref.current.contains(e.target)) setOpen(false); };
    document.addEventListener("mousedown", h);
    return () => document.removeEventListener("mousedown", h);
  }, []);
  const matches = useMemo(() => {
    const k = normName(q.trim());
    return list.filter((x) => !k || normName(x.name).includes(k));
  }, [q, list]);
  const sel = umpId ? list.find((x) => x.id === umpId) : null;
  return (
    <div ref={ref} style={{ flex: 1, minWidth: 0, position: "relative" }}>
      {sel && !open ? (
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, fontSize: 12.5, padding: "4px 8px", border: "1px solid #D1D6DB", borderRadius: 6, background: "#FFFFFF" }}>
          <span style={{ cursor: "pointer", flex: 1 }} onClick={() => { setQ(""); setOpen(true); }}>{sel.name}</span>
          <span style={{ cursor: "pointer", color: "var(--text-faint)" }} title="선택 해제" onClick={() => { setUmpId(""); setQ(""); }}>✕</span>
        </div>
      ) : (
        <input value={q} onChange={(e) => { setQ(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)} placeholder="주심 이름 검색" style={{ width: "100%", fontSize: 12.5 }} />
      )}
      {open && (
        <div className="card scrollhide" style={{ position: "absolute", zIndex: 30, width: "100%", marginTop: 4, maxHeight: 220, overflowY: "auto" }}>
          {matches.length === 0 && <div style={{ padding: "8px 10px", fontSize: 12, color: "var(--text-faint)" }}>검색 결과 없음</div>}
          {matches.map((x) => (
            <div key={x.id} className="pick-row" onClick={() => { setUmpId(x.id); setQ(""); setOpen(false); }}
              style={{ padding: "8px 10px", fontSize: 12.5, cursor: "pointer", borderBottom: "1px solid #F5F6F8", display: "flex", justifyContent: "space-between" }}>
              <span>{x.name}</span>
              <span className="mono" style={{ color: "var(--text-faint)" }}>{x.games}경기</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

// 주심 존 그림: 점선 = 기준 존, 색 선 = 이 주심이 경계를 넓게/좁게 잡는 정도 (보기 쉽게 확대한 표현)
function UmpireZoneSvg({ u, colorOf }) {
  const X0 = 48, X1 = 112, Y0 = 34, Y1 = 118, K = 2.2, CAP = 16;
  const off = (v) => Math.max(-CAP, Math.min(CAP, v * K));
  const L = X0 - off(u.left), R = X1 + off(u.right), T = Y0 - off(u.high), B = Y1 + off(u.low);
  const sgn = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;
  const side = (x1, y1, x2, y2, v) => <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={colorOf(v)} strokeWidth={3.5} strokeLinecap="round" />;
  return (
    <svg viewBox="0 0 160 152" width="150" height="143" style={{ flex: "none" }} role="img" aria-label="주심 스트라이크존 경향">
      <rect x={X0} y={Y0} width={X1 - X0} height={Y1 - Y0} fill="none" stroke="#9AA3AD" strokeWidth={1} strokeDasharray="3 3" />
      <rect x={L} y={T} width={R - L} height={B - T} fill="var(--accent)" fillOpacity={0.08} />
      {side(L, T, L, B, u.left)}{side(R, T, R, B, u.right)}{side(L, T, R, T, u.high)}{side(L, B, R, B, u.low)}
      <g fontSize="9" fill="var(--text-dim)" textAnchor="middle">
        <text x={80} y={12}>{`높은 ${sgn(u.high)}`}</text>
        <text x={80} y={147}>{`낮은 ${sgn(u.low)}`}</text>
        <text x={16} y={78}>좌측</text><text x={16} y={89}>{sgn(u.left)}</text>
        <text x={144} y={78}>우측</text><text x={144} y={89}>{sgn(u.right)}</text>
      </g>
    </svg>
  );
}

// 주심 존 경향: 선택한 주심이 같은 위치·카운트의 공을 평균 심판보다 얼마나 더 스트라이크로 잡는지 (경계선 콜 100개당 개수)
const UMP_BIG = 2;   // 이 이상이면 눈에 띄는 차이로 표시 (수축을 강화해 값이 약 절반으로 줄어, 기준도 3→2로 낮춰 "눈에 띄는" 주심 비율을 비슷하게 유지: 23% → 19%)
function UmpireNote({ mode, umpId, setUmpId }) {
  const list = useMemo(() => Object.entries(UMPIRE_ZONES || {}).map(([id, u]) => ({ id, ...u })).sort((a, b) => a.name.localeCompare(b.name)), []);
  if (!list.length) return null;
  const u = umpId ? UMPIRE_ZONES[umpId] : null;
  const sgn = (v) => `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(1)}`;
  // 존이 넓을수록 투수에게 유리 → 수비 모드에서 초록, 공격 모드에서 빨강
  const toneOfVal = (v) => (Math.abs(v) < UMP_BIG ? "var(--text-faint)" : ((v > 0) === (mode === "defense") ? "var(--good)" : "var(--bad)"));
  const SIDE = [["left", "좌측"], ["right", "우측"], ["high", "높은 쪽"], ["low", "낮은 쪽"]];
  const wide = u ? (u.csOver >= UMP_BIG ? "넓은 편" : u.csOver <= -UMP_BIG ? "좁은 편" : "평균 수준") : "";
  const top = u ? SIDE.map(([k, l]) => ({ k, l, v: u[k] })).sort((a, b) => Math.abs(b.v) - Math.abs(a.v))[0] : null;
  return (
    <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid #F1F3F5", fontSize: 12 }}>
      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
        <span style={{ color: "var(--text-faint)", fontSize: 11 }}>주심</span>
        <UmpirePicker list={list} umpId={umpId} setUmpId={setUmpId} />
      </div>
      {u && (
        <div style={{ marginTop: 6, display: "flex", gap: 10, alignItems: "center", flexWrap: "wrap" }}>
          <UmpireZoneSvg u={u} colorOf={toneOfVal} />
          <div style={{ flex: 1, minWidth: 190, lineHeight: 1.6, color: "var(--text-dim)" }}>
          <div>
            존이 <b style={{ color: toneOfVal(u.csOver) }}>{wide}</b>{" "}
            <span className="mono" style={{ color: toneOfVal(u.csOver) }}>({sgn(u.csOver)})</span>
            <span style={{ color: "var(--text-faint)" }}> · 경계선 콜 100개당 평균 심판보다 스트라이크 {sgn(u.csOver)}개</span>
          </div>
          <div style={{ fontSize: 11.5 }}>
            {SIDE.map(([k, l], i) => (
              <span key={k}>{i > 0 ? " · " : ""}{l} <span className="mono" style={{ color: toneOfVal(u[k]), fontWeight: Math.abs(u[k]) >= UMP_BIG ? 600 : 400 }}>{sgn(u[k])}</span></span>
            ))}
          </div>
          {top && Math.abs(top.v) >= UMP_BIG && (
            <div style={{ fontSize: 11.5, color: "var(--accent)" }}>
              {top.l} 경계 공을 {top.v > 0 ? "더 잡아주는" : "덜 잡아주는"} 편
              {mode === "offense" ? (top.v > 0 ? " — 이쪽 경계 공은 지켜보다 삼진 당하기 쉬우니 주의" : " — 이쪽 경계 공은 참아도 볼이 될 가능성이 높음") : (top.v > 0 ? " — 이쪽 경계를 노리면 스트라이크를 얻기 쉬움" : " — 이쪽 경계 공은 볼 판정이 나기 쉬움")}
            </div>
          )}
          </div>
        </div>
      )}
    </div>
  );
}

function PitchAdvicePanel({ mode, batter, pitcher, count, setCount, sit, umpId, setUmpId, todayMix, unknownBatter = null, unknownPitcher = null }) {
  const [showHelp, setShowHelp] = useState(false);
  const advice = useMemo(() => {
    if (!batter || !pitcher) return null;
    return recommend(ADVICE_DATA, {
      mode, balls: count.balls, strikes: count.strikes, sit, side: effectiveBatSide(batter, pitcher.throws),
      batterId: rawId(batter), pitcherId: rawId(pitcher), todayMix: todayMix?.[rawId(pitcher)] || null,
    });
  }, [mode, batter, pitcher, count.balls, count.strikes, sit.outs, sit.first, sit.second, sit.third, todayMix]);
  const bucket = countBucket(count.balls, count.strikes);
  const nm = (t) => PITCH_NAMES_KR[t] || t;
  // 칩 아래에 보여줄 근거: 타자/투수가 이 구종에서 리그 평균 대비 어떤지, 상황 영향
  // 지수에 영향을 주는 모든 요소를 부호와 함께 표시 (기준 컷 없음). 숫자는 모두 리그 평균 대비 %
  // 색: 초록 = 이 모드의 우리 편에 유리, 빨강 = 불리. 피해가 클수록 타자에게 유리 → 공격 모드는 그대로, 수비 모드는 반대. 헛스윙은 많을수록 투수에게 유리.
  // 공격 모드: 칠 만한/참을 구종은 "이 투수의 다른 구종과 비교한" 순위이므로 근거도 같은 기준(리그 평균 대비가 아님)으로 설명한다.
  // 지수 = 스윙당 가치 = 타구 피해/스윙 결과 수. 그래서 ①맞았을 때 타구 질 ②헛스윙 비율 두 가지로 나눠 비교한다.
  const offRef = useMemo(() => {
    const rows = advice?.rows || [];
    const W = rows.reduce((t, x) => t + x.p * (x.swing || 0), 0);
    if (!(W > 0)) return null;
    const dmg = rows.reduce((t, x) => t + x.p * (x.base || 0), 0) / W;
    const wh = rows.reduce((t, x) => t + x.p * (x.whiff || 0), 0) / W;
    return dmg > 0 && wh > 0 ? { dmg, wh } : null;
  }, [advice]);
  // 수비 모드: 던질 만한 구종 = 투구당 피해가 이 투수의 다른 구종보다 낮은 순. 같은 기준으로 ①피해 ②헛스윙을 비교한다.
  const defRef = useMemo(() => {
    const rows = advice?.rows || [];
    const P = rows.reduce((t, x) => t + x.p, 0);
    if (!(P > 0)) return null;
    const dmg = rows.reduce((t, x) => t + x.p * (x.base || 0), 0) / P;
    const wh = rows.reduce((t, x) => t + x.p * (x.whiff || 0), 0) / P;
    return dmg > 0 && wh > 0 ? { dmg, wh } : null;
  }, [advice]);
  const reasonsDefense = (r) => {
    const out = [];
    if (defRef) {
      const q = r.base / defRef.dmg, wh = r.whiff / defRef.wh;
      const sg = (x) => `${x >= 1 ? "+" : "−"}${Math.round(Math.abs(x - 1) * 100)}%`;
      {
        const small = Math.abs(q - 1) < 0.05, whOn = Math.abs(wh - 1) >= 0.05;
        const dmgTone = small ? "neutral" : (q < 1 ? "good" : "bad");
        const head = small ? "기대 피해 비슷" : `기대 피해 ${q < 1 ? "낮음" : "높음"}`;
        const parts = [{ t: `기준 구종${small ? "과" : "보다"} ${head} (${small ? "±5 이내" : sg(q).replace("%", "")}`, tone: dmgTone }];
        if (whOn) parts.push({ t: ` · 헛스윙 확률 ${(r.whiff * 100).toFixed(1)}% (기준 ${(defRef.wh * 100).toFixed(1)}%)`, tone: wh > 1 ? "good" : "bad" });
        parts.push({ t: ")", tone: dmgTone });
        out.push({ parts });
      }
    }
    if (!out.length) out.push({ t: "기준 구종과 비슷", tone: "neutral" });
    return out;
  };
  const reasonsOffense = (r) => {
    const out = [];
    if (offRef && r.swing > 0) {
      const q = (r.base / r.swing) / offRef.dmg, wh = (r.whiff / r.swing) / offRef.wh;
      const sg = (x) => `${x >= 1 ? "+" : "−"}${Math.round(Math.abs(x - 1) * 100)}%`;
      // 헛스윙은 피해 안에 이미 반영돼 있으므로(헛스윙=기대 타격·피해 0) 따로 세지 않고 괄호로 함께 표시
      {
        const small = Math.abs(q - 1) < 0.05, whOn = Math.abs(wh - 1) >= 0.05;
        const dmgTone = small ? "neutral" : (q > 1 ? "good" : "bad");
        const head = small ? "기대 타격 비슷" : `기대 타격 ${q > 1 ? "높음" : "낮음"}`;
        const parts = [{ t: `기준 구종${small ? "과" : "보다"} ${head} (${small ? "±5 이내" : sg(q).replace("%", "")}`, tone: dmgTone }];
        if (whOn) parts.push({ t: ` · 헛스윙 비율 ${(r.whiff / r.swing * 100).toFixed(1)}% (기준 ${(offRef.wh * 100).toFixed(1)}%)`, tone: wh < 1 ? "good" : "bad" });
        parts.push({ t: ")", tone: dmgTone });
        out.push({ parts });
      }
    }
    if (!out.length) out.push({ t: "기준 구종과 비슷", tone: "neutral" });
    return out;
  };
  const TONE_COLOR = { good: "var(--good)", bad: "var(--bad)", neutral: "var(--text-dim)" };
  const Why = ({ type, rs }) => (rs.length ? (
    <div style={{ fontSize: 11, color: "var(--text-faint)", margin: "-3px 0 5px 2px" }}>
      <b style={{ color: "var(--text-dim)" }}>{nm(type)}</b>{" — "}
      {rs.map((x, k) => (
        <span key={k}>{k > 0 ? " · " : ""}{x.parts ? x.parts.map((q, m) => <span key={m} style={{ color: TONE_COLOR[q.tone], fontWeight: 600 }}>{q.t}</span>) : <span style={{ color: TONE_COLOR[x.tone], fontWeight: 600 }}>{x.t}</span>}</span>
      ))}
    </div>
  ) : null);
  const idxOf = (r) => (r.index != null ? Math.max(0, Math.round(r.index)) : null);   // 상황 항이 커서 음수가 되면 0으로 표시
  const fmtIdx = (r) => (idxOf(r) != null ? ` · 지수 ${idxOf(r)}` : "");
  const Chip = ({ children, tone }) => (
    <span style={{ fontSize: 11.5, padding: "3px 8px", borderRadius: 6, fontWeight: 600,
      background: tone === "good" ? "var(--accent-bg)" : "#F1F3F5", color: tone === "good" ? "var(--accent)" : "var(--text-dim)" }}>{children}</span>
  );
  return (
    <div className="card" style={{ padding: 16 }}>
      <div className="headline" style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 10 }}>볼카운트 · 투구 추천</div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 8 }}>
        <div style={{ display: "flex", gap: 14 }}>
          <CountDots label="B" total={3} value={count.balls} color="var(--good)" onChange={(v) => setCount(c => ({ ...c, balls: v }))} />
          <CountDots label="S" total={2} value={count.strikes} color="var(--bad)" onChange={(v) => setCount(c => ({ ...c, strikes: v }))} />
        </div>
        <span className="mono" style={{ fontSize: 12, color: "var(--text-dim)" }}>{count.balls}-{count.strikes} · {BUCKET_LABEL[bucket]}</span>
      </div>
      {!batter || !pitcher ? (
        <div style={{ fontSize: 12, color: "var(--text-faint)", marginTop: 10 }}>
          {(!batter && unknownBatter) || (!pitcher && unknownPitcher)
            ? <b style={{ color: "var(--bad)" }}>데이터 없음 — {[!batter && unknownBatter ? `타자 ${unknownBatter.name}` : null, !pitcher && unknownPitcher ? `투수 ${unknownPitcher.name}` : null].filter(Boolean).join(", ")}</b>
            : "타자와 투수를 지정하면 추천이 표시됩니다."}
        </div>
      ) : !advice?.ok ? (
        <div style={{ fontSize: 12, color: "var(--text-faint)", marginTop: 10, lineHeight: 1.5 }}>{advice?.reason || "추천을 계산하지 못했습니다."}</div>
      ) : (
        <div style={{ marginTop: 12 }}>
          <div style={{ fontSize: 11, color: "var(--text-faint)", marginBottom: 6 }}>
            {mode === "offense" ? "예상 구종" : "구종별 평가"} <span style={{ opacity: 0.8 }}>· 지수 100 = 기준 구종</span>
            <button onClick={() => setShowHelp(v => !v)} title="기준 구종이란?" style={{ marginLeft: 6, width: 16, height: 16, borderRadius: 8, border: "1px solid #D1D6DB", background: showHelp ? "#EEF1F4" : "#fff", color: "var(--text-dim)", fontSize: 10.5, lineHeight: "14px", padding: 0, cursor: "pointer" }}>?</button>
          </div>
          {showHelp && (
            <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginBottom: 8, lineHeight: 1.5, background: "#F8F9FA", borderRadius: 6, padding: "6px 8px" }}>
              <b>기준 구종</b> = 이 투수의 구종들을 던지는 비율대로 섞어, 이 타자·현재 볼카운트 기준으로 계산한 가상의 구종 (지수 100).
              {mode === "offense"
                ? " 지수 120 = 기준 구종보다 스윙당 기대 가치가 20% 높음 → 타자에게 유리."
                : " 지수 85 = 기준 구종보다 투구당 기대 피해가 15% 낮음 → 투수에게 유리 (낮을수록 좋음)."}
              {" "}리그 평균과 비교한 값이 아닙니다. 구종 목록 아래 괄호 안 %도 같은 기준 구종 대비 차이입니다.
            </div>
          )}
          {advice.rows.filter(r => r.p >= 0.01).slice(0, 6).map(r => (
            <div key={r.type} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
              <span style={{ width: 62, fontSize: 12 }}>{nm(r.type)}</span>
              <div style={{ flex: 1, height: 8, background: "#F1F3F5", borderRadius: 4, overflow: "hidden" }}>
                <div style={{ width: `${Math.round(r.p * 100)}%`, height: "100%", background: "var(--accent)", opacity: 0.55 }} />
              </div>
              <span className="mono" style={{ width: 34, textAlign: "right", fontSize: 11.5, color: "var(--text-dim)" }}>{Math.round(r.p * 100)}%</span>
              <span className="mono" style={{ width: 30, textAlign: "left", fontSize: 10.5, color: "var(--text-faint)" }} title="오늘 던진 구종 비율을 반영해 평소 예상보다 달라진 정도(%p)">{r.p0 != null && Math.abs(Math.round((r.p - r.p0) * 100)) >= 2 ? `${r.p > r.p0 ? "▲" : "▼"}${Math.abs(Math.round((r.p - r.p0) * 100))}` : ""}</span>
              <span className="mono" style={{ width: 52, textAlign: "right", fontSize: 11, color: "var(--text-faint)" }}>{idxOf(r) != null ? `지수 ${idxOf(r)}` : ""}</span>
            </div>
          ))}
          <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid #F1F3F5" }}>
            {mode === "offense" ? (
              <>
                <div style={{ fontSize: 11, color: "var(--text-faint)", marginBottom: 5 }}>상대적으로 칠 만한 구종 <span style={{ opacity: 0.8 }}>· 이 타자 상대 이 투수의 기준 구종과 비교</span></div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
                  {advice.look.length ? advice.look.map(r => <Chip key={r.type} tone="good">{nm(r.type)} {Math.round(r.p * 100)}%{fmtIdx(r)}</Chip>) : <span style={{ fontSize: 12, color: "var(--text-faint)" }}>뚜렷한 우위 구종 없음</span>}
                </div>
                {advice.look.map(r => {
                  const rs = reasonsOffense(r);
                  return <Why key={r.type} type={r.type} rs={rs} />;
                })}
                {advice.avoid.length > 0 && (
                  <>
                    <div style={{ fontSize: 11, color: "var(--text-faint)", marginBottom: 5 }}>참을 구종</div>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 8 }}>
                      {advice.avoid.map(r => <Chip key={r.type}>{nm(r.type)} {Math.round(r.p * 100)}%{fmtIdx(r)}</Chip>)}
                    </div>
                    {advice.avoid.map(r => <Why key={r.type} type={r.type} rs={reasonsOffense(r)} />)}
                  </>
                )}
              </>
            ) : (
              <>
                <div style={{ fontSize: 11, color: "var(--text-faint)", marginBottom: 5 }}>던질 만한 구종 (유리한 순) <span style={{ opacity: 0.8 }}>· 이 타자 상대 이 투수의 기준 구종과 비교</span></div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginBottom: 6 }}>
                  {advice.throw.map(r => <Chip key={r.type} tone="good">{nm(r.type)}{fmtIdx(r)}</Chip>)}
                </div>
                {advice.throw.map(r => <Why key={"w" + r.type} type={r.type} rs={reasonsDefense(r)} />)}
                {advice.avoid.length > 0 && (
                  <div style={{ fontSize: 11.5, color: "var(--text-dim)", marginTop: 6 }}>피하는 게 좋은 구종: {advice.avoid.map(r => nm(r.type)).join(", ")}</div>
                )}
              </>
            )}
            {advice.zones.length > 0 && (
              <div style={{ fontSize: 12, color: "var(--text-dim)", marginTop: 8, lineHeight: 1.6 }}>
                <span style={{ color: "var(--text-faint)" }}>{mode === "offense" ? "노려볼 코스" : "타자가 약한 코스"}</span>
                {[...new Set(advice.zones.map(z => z.type))].map(t => (
                  <div key={t}>
                    {mode === "offense" && <b style={{ marginRight: 6 }}>{nm(t)}</b>}
                    {advice.zones.filter(z => z.type === t).map(z => `${z.label} (평소 ${Math.round(z.usage * 100)}%)`).join(" · ")}
                  </div>
                ))}
              </div>
            )}
          </div>
          <UmpireNote mode={mode} umpId={umpId} setUmpId={setUmpId} />
        </div>
      )}
    </div>
  );
}
// 시즌 전통 기록 (MLB 공식 Stats API에서 선수별로 받아옴 · 참고용 표시, 추천 점수에는 반영하지 않음)
function useSeasonStats(id, group, season) {
  const [st, setSt] = useState({ stat: null, state: "idle" });
  useEffect(() => {
    if (!id) { setSt({ stat: null, state: "idle" }); return undefined; }
    let dead = false;
    setSt({ stat: null, state: "loading" });
    fetchSeasonStats(id, group, season)
      .then((stat) => { if (!dead) setSt({ stat, state: stat ? "ok" : "none" }); })
      .catch(() => { if (!dead) setSt({ stat: null, state: "err" }); });
    return () => { dead = true; };
  }, [id, group, season]);
  return st;
}
// MLB API 이름("First Last")과 앱 데이터 이름("Last, First") 모두에서 성만 뽑음
const shortName = (n) => (!n ? "" : n.includes(",") ? n.split(",")[0].trim() : n.trim().split(/\s+/).slice(-1)[0]);
// 앱 데이터에 없는 선수 전용: 포지션·투타 손과 그 시즌 마이너리그 기록 (MLB 공식 API · 참고용)
function UnknownPlayerExtra({ id, group, season }) {
  const [info, setInfo] = useState(null);
  const [minor, setMinor] = useState({ state: "loading", rows: [] });
  useEffect(() => {
    let dead = false;
    setInfo(null); setMinor({ state: "loading", rows: [] });
    fetchPersonInfo(id).then((x) => { if (!dead) setInfo(x); }).catch(() => {});
    fetchMinorStats(id, group, season)
      .then((rows) => { if (!dead) setMinor({ state: rows.length ? "ok" : "none", rows }); })
      .catch(() => { if (!dead) setMinor({ state: "err", rows: [] }); });
    return () => { dead = true; };
  }, [id, group, season]);
  const hand = info && (info.throws || info.bats)
    ? `${info.throws === "L" ? "좌투" : info.throws === "R" ? "우투" : "?투"}${info.bats === "L" ? "좌타" : info.bats === "R" ? "우타" : info.bats === "S" ? "양타" : "?타"}`
    : null;
  const line = (r) => group === "hitting"
    ? `${r.stat.avg ?? "-"}/${r.stat.obp ?? "-"}/${r.stat.slg ?? "-"} · ${r.stat.plateAppearances ?? "-"}타석 · ${r.stat.homeRuns ?? 0}홈런`
    : `ERA ${r.stat.era ?? "-"} · ${r.stat.inningsPitched ?? "-"}이닝 · ${r.stat.strikeOuts ?? 0}K · WHIP ${r.stat.whip ?? "-"}`;
  return (
    <div style={{ marginTop: 8, paddingTop: 6, borderTop: "1px dashed #D1D6DB", fontSize: 11, color: "var(--text-dim)" }}>
      <div>{info ? [info.pos, hand].filter(Boolean).join(" · ") || "포지션·투타 정보 없음" : "포지션·투타 불러오는 중…"}</div>
      <div style={{ marginTop: 3, color: "var(--text-faint)" }}>
        {minor.state === "loading" ? "마이너 기록을 불러오는 중…" : minor.state === "err" ? "마이너 기록을 불러오지 못했습니다"
          : minor.state === "none" ? `${season} 시즌 마이너 기록 없음`
          : minor.rows.map((r) => <div key={r.level}><b style={{ color: "var(--text-dim)" }}>{r.level}</b> {line(r)}</div>)}
      </div>
    </div>
  );
}
// 앱 데이터에 없는 선수의 투타 손 (MLB API, 한 번 받으면 캐시)
function useUnknownInfo(id) {
  const [st, setSt] = useState({ id: null, info: null, err: false });
  useEffect(() => {
    if (!id) return undefined;
    let dead = false;
    fetchPersonInfo(id).then((info) => { if (!dead) setSt({ id, info, err: false }); })
      .catch(() => { if (!dead) setSt({ id, info: null, err: true }); });
    return () => { dead = true; };
  }, [id]);
  return !id || st.id !== id ? { info: null, err: false, loading: !!id } : { info: st.info, err: st.err, loading: false };
}
function SeasonStatsBox({ id, group, season: defaultSeason, name, unknown = false }) {
  const [season, setSeason] = useState(defaultSeason);   // 시즌 글자를 눌러 다른 시즌 기록도 볼 수 있음
  useEffect(() => { setSeason(defaultSeason); }, [defaultSeason]);
  const thisYear = new Date().getFullYear();
  const years = []; for (let y = Math.max(thisYear, defaultSeason); y >= 2015; y--) years.push(y);
  const { stat, state } = useSeasonStats(id, group, season);
  const v = (x) => (x === undefined || x === null || x === "" ? "-" : String(x));
  let items = [];
  if (stat && group === "hitting") {
    items = [["타율", stat.avg], ["타수", stat.atBats], ["안타", stat.hits], ["홈런", stat.homeRuns], ["타점", stat.rbi], ["득점", stat.runs], ["도루", stat.stolenBases],
      ["볼넷", stat.baseOnBalls], ["삼진", stat.strikeOuts], ["출루율", stat.obp], ["장타율", stat.slg], ["OPS", stat.ops]];
  } else if (stat && group === "pitching") {
    const gp = Number(stat.gamesPitched ?? stat.gamesPlayed ?? 0), gs = Number(stat.gamesStarted ?? 0);
    const reliever = gp > 0 && gs / gp < 0.5;
    items = [["ERA", stat.era], ["경기", stat.gamesPitched ?? stat.gamesPlayed], ["이닝", stat.inningsPitched], ["승", stat.wins], ["패", stat.losses]];
    if (reliever) items.push(["홀드", stat.holds], ["세이브", stat.saves]);
    items.push(["탈삼진", stat.strikeOuts], ["피안타율", stat.avg], ["피홈런", stat.homeRuns], ["볼넷", stat.baseOnBalls], ["WHIP", stat.whip]);
  }
  const isBat = group === "hitting";
  const cols = Math.ceil(items.length / 2) || 6;   // 두 줄로 배치
  return (
    <div style={{ flex: "1 1 300px", minWidth: 0, padding: "8px 10px", borderRadius: 8, background: isBat ? "var(--accent-bg)" : "#FFF4E6", border: `1px solid ${isBat ? "var(--accent-border)" : "#FFD8A8"}` }}>
      <div style={{ fontSize: 11, fontWeight: 700, color: isBat ? "var(--accent)" : "#D9480F", marginBottom: 6 }}>
        {isBat ? "타자" : "투수"} {name ? `· ${name}` : ""} <select value={season} onChange={(e) => setSeason(Number(e.target.value))} title="눌러서 다른 시즌 기록 보기"
          style={{ fontSize: 11, fontWeight: 400, color: "var(--text-dim)", background: "rgba(255,255,255,0.7)", border: "1px solid #D1D6DB", borderRadius: 4, padding: "0 2px", cursor: "pointer" }}>
          {years.map((y) => <option key={y} value={y}>{y} 시즌</option>)}
        </select>
      </div>
      {state === "ok" ? (
        <div style={{ display: "grid", gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`, gap: "6px 2px" }}>
          {items.map(([k, x]) => (
            <div key={k} style={{ textAlign: "center" }}>
              <div className="mono" style={{ fontSize: 12.5, fontWeight: 700, color: "var(--text)" }}>{v(x)}</div>
              <div style={{ fontSize: 9.5, color: "var(--text-faint)", whiteSpace: "nowrap" }}>{k}</div>
            </div>
          ))}
        </div>
      ) : (
        <div style={{ fontSize: 11, color: "var(--text-faint)" }}>
          {state === "loading" ? "기록을 불러오는 중…" : state === "none" ? "이 시즌 MLB 기록이 없습니다" : state === "err" ? "기록을 불러오지 못했습니다" : "-"}
        </div>
      )}
      {unknown && <UnknownPlayerExtra id={id} group={group} season={season} />}
    </div>
  );
}
// ===== 선수 서번트 탭: Savant 퍼센타일 막대 + 시즌 기록 + 구종 비율 (퍼센타일은 data-pipeline 23a번 산출물) =====
const SAVANT_GROUPS = {
  hitting: [
    ["타격", [["xwoba", "xwOBA", "rate"], ["xba", "xBA", "rate"], ["xslg", "xSLG", "rate"], ["exit_velocity", "평균 타구 속도", "n1"], ["brl_percent", "배럴 타구 %", "pct"],
      ["hard_hit_percent", "강한 타구 %", "pct"], ["bat_speed", "배트 속도", "n1"], ["squared_up_rate", "정타 %", "pct"], ["chase_percent", "유인구 추격 %", "pct"],
      ["whiff_percent", "헛스윙 %", "pct"], ["k_percent", "삼진 %", "pct"], ["bb_percent", "볼넷 %", "pct"]]],
    ["수비", [["oaa", "수비 범위", "int"], ["arm_strength", "송구 강도", "n1"]]],
    ["주루", [["sprint_speed", "스프린트 속도", "n1"]]],
  ],
  pitching: [
    ["투구", [["xera", "xERA", "era"], ["xba", "xBA", "rate"], ["fb_velocity", "패스트볼 구속", "n1"], ["exit_velocity", "평균 피타구 속도", "n1"], ["chase_percent", "유인구 추격 %", "pct"],
      ["whiff_percent", "헛스윙 %", "pct"], ["k_percent", "삼진 %", "pct"], ["bb_percent", "볼넷 %", "pct"], ["brl_percent", "배럴 타구 허용 %", "pct"],
      ["hard_hit_percent", "강한 타구 허용 %", "pct"]]],
  ],
};
const mixRgb = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
// 퍼센타일 색: 낮음 = 파랑, 50 = 회색, 높음 = 빨강 (Savant 와 같이 높을수록 좋은 쪽으로 이미 뒤집힌 값)
const pctColor = (p) => `rgb(${(p < 50 ? mixRgb([59, 110, 168], [176, 190, 192], p / 50) : mixRgb([176, 190, 192], [208, 49, 45], (p - 50) / 50)).join(",")})`;
function fmtSavantVal(kind, v) {
  if (v == null || Number.isNaN(v)) return "";
  if (kind === "rate") return v.toFixed(3).replace(/^0/, "");
  if (kind === "era") return v.toFixed(2);
  if (kind === "n1") return v.toFixed(1);
  if (kind === "pct") return `${v.toFixed(1)}%`;
  return String(Math.round(v));
}
const flipName = (n) => (!n ? "" : n.includes(",") ? n.split(",").slice(1).join(",").trim() + " " + n.split(",")[0].trim() : n);
const headshotUrl = (id) => `https://img.mlbstatic.com/mlb-photos/image/upload/d_people:generic:headshot:67:current.png/w_160,q_auto:best/v1/people/${id}/headshot/67/current`;
// 투수의 상대 타석 방향별 구종 비율 (카운트별 표를 투구 수로 가중해 합침 — 최근 시즌 가중 합산이라 한 시즌 값과 다를 수 있음)
function pitchUsageBySide(id) {
  const cm = PITCHER_COUNT_MIX[id];
  if (!cm) return null;
  const out = {};
  ["L", "R"].forEach((side) => {
    const acc = {}; let tot = 0;
    Object.values(cm[side] || {}).forEach((c) => { Object.entries(c.mix || {}).forEach(([t, s]) => { acc[t] = (acc[t] || 0) + s * c.n; }); tot += c.n; });
    out[side] = tot ? Object.fromEntries(Object.entries(acc).map(([t, v]) => [t, v / tot])) : {};
  });
  return out;
}
function PercentileBars({ group, data }) {
  const groups = SAVANT_GROUPS[group].map(([title, items]) => [title, items.filter(([k]) => data?.p?.[k] != null)]).filter(([, items]) => items.length);
  if (!groups.length) return <div style={{ fontSize: 12, color: "var(--text-faint)", padding: "8px 0" }}>이 시즌의 퍼센타일 지표가 없습니다.</div>;
  return (
    <div>
      {groups.map(([title, items]) => (
        <div key={title} style={{ marginTop: 10 }}>
          <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-dim)", borderBottom: "1px solid #E5E8EB", paddingBottom: 3, marginBottom: 5 }}>{title}</div>
          {items.map(([k, label, kind]) => {
            const p = data.p[k], v = data.v?.[k];
            return (
              <div key={k} style={{ display: "flex", alignItems: "center", gap: 8, height: 22 }}>
                <div style={{ width: 124, textAlign: "right", fontSize: 11.5, color: "var(--text-dim)", flexShrink: 0 }}>{label}</div>
                <div style={{ position: "relative", flex: 1, height: 14, background: "#EEF1F3", borderRadius: 7 }}>
                  <div style={{ width: `clamp(11px, ${p}%, calc(100% - 11px))`, height: "100%", background: pctColor(p), borderRadius: 7 }} />
                  <div className="mono" style={{ position: "absolute", top: -4, left: `clamp(0px, calc(${p}% - 11px), calc(100% - 22px))`, width: 22, height: 22, borderRadius: 11, background: pctColor(p), color: "#fff", fontSize: p >= 100 ? 9 : 10, letterSpacing: p >= 100 ? -0.3 : 0, fontWeight: 700, display: "flex", alignItems: "center", justifyContent: "center", border: "2px solid #fff", boxSizing: "border-box" }}>{p}</div>
                </div>
                <div className="mono" style={{ width: 50, fontSize: 11.5, color: "var(--text-dim)", flexShrink: 0 }}>{fmtSavantVal(kind, v)}</div>
              </div>
            );
          })}
        </div>
      ))}
    </div>
  );
}
const PITCH_COLORS = { FF: "#C62828", FA: "#C62828", SI: "#E8892B", FC: "#7B4A2A", SL: "#B5A800", ST: "#1C7C8C", SV: "#5B7DB1", CU: "#2AB3E8", CS: "#7A4FB5", KC: "#7A4FB5", CH: "#2E9E5B", FS: "#7FB069", FO: "#7FB069", KN: "#868E96", EP: "#868E96" };
const HEAT_RGB = ["#AEB8E0", "#8FA1D6", "#C9A9B8", "#E58C8C", "#D6403F", "#C62828"];
// 위치 표본([x, z, …] 0.1피트 정수)의 밀도 히트맵 캔버스 (포수 시점 좌표, 밀도 단계는 src/pitchHeat.js). 스트라이크존은 가로 ±0.83피트·세로 1.5~3.5피트 고정
function HeatCanvas({ p }) {
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current; if (!cv) return;
    const { levels, w, h } = densityLevels(p);
    const px = 4, ctx = cv.getContext("2d");
    cv.width = w * px; cv.height = h * px;
    ctx.clearRect(0, 0, cv.width, cv.height);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const l = levels[y * w + x]; if (!l) continue;
      ctx.fillStyle = HEAT_RGB[l - 1]; ctx.fillRect(x * px, y * px, px, px);
    }
    const X = (ft) => ((ft - HEAT.X0) / HEAT.CELL) * px, Y = (ft) => ((HEAT.Z1 - ft) / HEAT.CELL) * px;
    ctx.strokeStyle = "#222"; ctx.lineWidth = 2; ctx.setLineDash([8, 5]);
    ctx.strokeRect(X(-0.83), Y(3.5), X(0.83) - X(-0.83), Y(1.5) - Y(3.5));
    ctx.setLineDash([]); ctx.fillStyle = "#E5E5E5"; ctx.beginPath();
    [[-0.7, 0.35], [0.7, 0.35], [0.6, 0.2], [0, 0.1], [-0.6, 0.2]].forEach(([a, b], i) => (i ? ctx.lineTo(X(a), Y(b)) : ctx.moveTo(X(a), Y(b)))); ctx.fill();
  }, [p]);
  return <canvas ref={ref} style={{ display: "block", width: "100%", height: "auto" }} />;
}
// 히트맵 카드 하나 (제목 색은 구종 색 등으로 지정)
function HeatCard({ title, color, sub, p, extra }) {
  return (
    <div style={{ border: "1px solid #E5E8EB", borderRadius: 8, overflow: "hidden", minWidth: 0 }}>
      <div style={{ padding: "5px 8px", borderBottom: "1px solid #E5E8EB" }}>
        <div style={{ fontSize: 12.5, fontWeight: 700, color: color || "#495057" }}>{title}</div>
        <div className="mono" style={{ fontSize: 10, color: "var(--text-faint)" }}>{sub}{extra}</div>
      </div>
      <HeatCanvas p={p} />
    </div>
  );
}
// 구종 가치: Savant RV/100(투구 100개당 런 가치, 클수록 투수에게 좋음). ±1 이상이면 초록/빨강, 그 안쪽은 평균 수준이라 진한 회색, 투구 100개 미만은 연한 회색
function PitchHeatCard({ type, info, val }) {
  const extra = val ? (
    <span style={{ marginLeft: 6, fontWeight: 700, color: val[0] < 100 ? "var(--text-faint)" : val[1] >= 1 ? "#2F9E44" : val[1] <= -1 ? "#E03131" : "var(--text-dim)" }}>
      RV/100 {val[1] > 0 ? "+" : ""}{val[1].toFixed(1)}
    </span>
  ) : null;
  return <HeatCard title={PITCH_NAMES_KR[type] || type} color={PITCH_COLORS[type]} sub={`${info.n}구`} extra={extra} p={info.p} />;
}
// 타자의 타격(배트에 맞힌 공)·헛스윙 위치 지도 (시즌별 최근 표본). 표본이 너무 적으면(15개 미만) 그 지도는 숨긴다
function BatterSwingMaps({ id, year }) {
  const d = BATTER_SWING_LOC[id]?.[String(year)];
  if (!d) return null;
  const cards = [["타격", d.nc, d.c], ["헛스윙", d.nw, d.w]].filter(([, , p]) => p && p.length >= 30);
  if (!cards.length) return null;
  return (
    <div style={{ marginTop: 12 }}>
      <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-dim)", borderBottom: "1px solid #E5E8EB", paddingBottom: 3, marginBottom: 6 }}>스윙 존 <span style={{ fontWeight: 400, color: "var(--text-faint)" }}>({year} 시즌)</span></div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: 8 }}>
        {cards.map(([t, n, p]) => <HeatCard key={t} title={t} color="#495057" sub={`${n}회`} p={p} />)}
      </div>
    </div>
  );
}
function PitchHeatmaps({ id, year }) {
  const data = PITCH_LOCATIONS[id]?.[String(year)];
  const types = data ? Object.entries(data).sort((a, b) => b[1].n - a[1].n) : [];
  if (!types.length) return null;
  return (
    <div style={{ marginTop: 12 }}>
      <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-dim)", borderBottom: "1px solid #E5E8EB", paddingBottom: 3, marginBottom: 6 }}>투구 위치 <span style={{ fontWeight: 400, color: "var(--text-faint)" }}>({year} 시즌)</span></div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(150px, 1fr))", gap: 8 }}>
        {types.map(([t, info]) => <PitchHeatCard key={t} type={t} info={info} val={PITCH_VALUE[id]?.[String(year)]?.[t]} />)}
      </div>
    </div>
  );
}
// 구종별 무브먼트 그래프 (포수 시점: 오른쪽이 1루 쪽. 저장값 x 는 3루 쪽이 +라서 그릴 때 부호를 뒤집는다). 점은 그 시즌 가장 최근 최대 100구(0.5인치 정수 → 인치), 빗금 원은 리그 평균(같은 투구 손)
const MOVE_R = 28, MOVE_SIZE = 400;
function PitchMovement({ id, year }) {
  const d = PITCH_MOVEMENT[id]?.[String(year)];
  const lg = (d && LEAGUE_MOVEMENT[String(year)]?.[d.h]) || {};
  const types = d ? Object.entries(d.t).sort((a, b) => b[1].n - a[1].n) : [];
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current; if (!cv || !d) return;
    const k = 2, S = MOVE_SIZE, ctx = cv.getContext("2d");
    cv.width = S * k; cv.height = S * k; ctx.setTransform(k, 0, 0, k, 0, 0);
    ctx.clearRect(0, 0, S, S);
    const cx = S / 2, cy = S / 2 + 6, sc = (S / 2 - 22) / MOVE_R;
    const X = (v) => cx - v * sc, Y = (v) => cy - v * sc;   // 저장값 x(3루 쪽 +)를 포수 시점으로 뒤집음
    ctx.fillStyle = "#E8F0F3"; ctx.beginPath(); ctx.arc(cx, cy, 26 * sc, 0, 7); ctx.fill();
    ctx.strokeStyle = "#7E9AA5"; ctx.lineWidth = 1;
    [6, 12, 18, 24].forEach((r) => { ctx.setLineDash(r % 12 ? [4, 4] : []); ctx.beginPath(); ctx.arc(cx, cy, r * sc, 0, 7); ctx.stroke(); });
    ctx.setLineDash([]); ctx.beginPath(); ctx.moveTo(cx - 26 * sc, cy); ctx.lineTo(cx + 26 * sc, cy); ctx.moveTo(cx, cy - 26 * sc); ctx.lineTo(cx, cy + 26 * sc); ctx.stroke();
    ctx.fillStyle = "#5C7782"; ctx.font = "10px sans-serif"; ctx.textAlign = "left";
    [6, 12, 18, 24].forEach((r) => { ctx.fillText(`${r}"`, cx + r * sc + 2, cy + 11); ctx.fillText(`${r}"`, cx + 3, Y(r) - 2); });
    ctx.textAlign = "center"; ctx.font = "11px sans-serif";
    ctx.fillText("◀ 3루 쪽   무브먼트 방향   1루 쪽 ▶", cx, 13);
    // 리그 평균(빗금 원)
    types.forEach(([t]) => {
      const L = lg[t]; if (!L) return;
      const col = PITCH_COLORS[t] || "#495057";
      ctx.save(); ctx.beginPath(); ctx.arc(X(L.x), Y(L.z), 5 * sc, 0, 7); ctx.clip();
      ctx.fillStyle = col + "22"; ctx.fillRect(0, 0, S, S);
      ctx.strokeStyle = col + "99"; ctx.lineWidth = 1;
      for (let i = -S; i < S * 2; i += 5) { ctx.beginPath(); ctx.moveTo(i, S); ctx.lineTo(i + S, 0); ctx.stroke(); }
      ctx.restore();
    });
    // 투구 점 (적게 던진 구종부터 그려 많이 던진 구종이 위로 오게)
    [...types].reverse().forEach(([t, info]) => {
      const col = PITCH_COLORS[t] || "#495057";
      ctx.fillStyle = col + "BF"; ctx.strokeStyle = col; ctx.lineWidth = 1;
      for (let i = 0; i + 1 < info.m.length; i += 2) {
        ctx.beginPath(); ctx.arc(X(info.m[i] / 2), Y(info.m[i + 1] / 2), 4.2, 0, 7); ctx.fill(); ctx.stroke();
      }
    });
    // 팔 각도: 0도 = 수평, 90도 = 머리 위. 포수 시점이라 우투는 왼쪽, 좌투는 오른쪽 아래 모서리 (글자는 몸통 아래에 따로 둠)
    if (d.a != null) {
      const dir = d.h === "L" ? 1 : -1, sx = d.h === "L" ? S - 44 : 44, sy = S - 66, a = (d.a * Math.PI) / 180;
      ctx.strokeStyle = "#8AA3AD"; ctx.lineWidth = 5; ctx.lineCap = "round";
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(sx, sy + 22); ctx.stroke();
      ctx.strokeStyle = "#222"; ctx.lineWidth = 4;
      const ex = sx + dir * 34 * Math.cos(a), ey = sy - 34 * Math.sin(a);
      ctx.beginPath(); ctx.moveTo(sx, sy); ctx.lineTo(ex, ey); ctx.stroke();
      ctx.fillStyle = "#222"; ctx.beginPath(); ctx.arc(ex, ey, 4, 0, 7); ctx.fill();
      ctx.lineCap = "butt"; ctx.fillStyle = "#5C7782"; ctx.font = "10px sans-serif"; ctx.textAlign = "center";
      ctx.fillText("팔 각도", sx, S - 24);
      ctx.fillStyle = "#222"; ctx.font = "bold 14px sans-serif"; ctx.fillText(`${d.a}°`, sx, S - 8);
    }
  }, [d, lg]);
  if (!types.length) return null;
  const cell = { textAlign: "center", padding: "2px 6px", whiteSpace: "nowrap" };
  return (
    <div style={{ marginTop: 12 }}>
      <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-dim)", borderBottom: "1px solid #E5E8EB", paddingBottom: 3, marginBottom: 6 }}>
        구종별 무브먼트 <span style={{ fontWeight: 400, color: "var(--text-faint)" }}>({year} 시즌)</span>
      </div>
      <canvas ref={ref} style={{ display: "block", width: "100%", maxWidth: 420, height: "auto", margin: "0 auto", aspectRatio: "1" }} />
      <div className="mono" style={{ overflowX: "auto", marginTop: 6 }}>
        <table style={{ borderCollapse: "collapse", margin: "0 auto", fontSize: 12 }}>
          <tbody>
            <tr><td />{types.map(([t]) => <td key={t} style={{ ...cell, fontWeight: 700, color: PITCH_COLORS[t] || "#495057" }}>{PITCH_NAMES_KR[t] || t}</td>)}</tr>
            <tr><td style={{ ...cell, color: "var(--text-faint)" }}>비율</td>{types.map(([t, i]) => <td key={t} style={cell}>{d.N ? Math.round((i.n / d.N) * 100) : "-"}%</td>)}</tr>
            <tr><td style={{ ...cell, color: "var(--text-faint)" }}>구속</td>{types.map(([t, i]) => <td key={t} style={cell}>{i.v ?? "-"}</td>)}</tr>
            <tr><td style={{ ...cell, color: "var(--text-faint)" }}>{d.h === "L" ? "좌투" : "우투"} 평균</td>{types.map(([t]) => <td key={t} style={{ ...cell, color: "var(--text-faint)" }}>{lg[t]?.v ?? "-"}</td>)}</tr>
          </tbody>
        </table>
      </div>
    </div>
  );
}
// 타자의 타구 속도 × 발사각 산점도 (시즌별 최근 최대 250개). 점 색: 배럴 타구 / 강한 타구(95mph 이상) / 그 외, 배럴 영역 윤곽은 15e 가 데이터에서 뽑은 값(고속 구간은 barrelBands 가 근사로 이음)
const BB_COLOR = { barrel: "#C62828", hard: "#E8892B", other: "#7E9AA5" };
function BattedBallChart({ id, year }) {
  const d = BATTED_BALLS[id]?.[String(year)];
  const data = useMemo(() => (d ? batted(d.p) : null), [d]);
  const ref = useRef(null);
  useEffect(() => {
    const cv = ref.current; if (!cv || !data) return;
    const k = 2, W = 560, H = 380, ctx = cv.getContext("2d");
    cv.width = W * k; cv.height = H * k; ctx.setTransform(k, 0, 0, k, 0, 0); ctx.clearRect(0, 0, W, H);
    const L = 56, T = 22, PW = 440, PH = 300, vmin = 40, vmax = 120, amin = -70, amax = 80;
    const X = (v) => L + ((v - vmin) / (vmax - vmin)) * PW, Y = (a) => T + ((amax - a) / (amax - amin)) * PH;
    ctx.fillStyle = "#F1F5F0"; ctx.fillRect(L, Y(SWEET_SPOT[1]), PW, Y(SWEET_SPOT[0]) - Y(SWEET_SPOT[1]));
    ctx.fillStyle = "#7FA37A"; ctx.font = "10px sans-serif"; ctx.textAlign = "left"; ctx.fillText(`스윗스팟 ${SWEET_SPOT[0]}~${SWEET_SPOT[1]}°`, L + 5, Y(SWEET_SPOT[1]) + 12);
    ctx.strokeStyle = "#E6EAED"; ctx.lineWidth = 1; ctx.fillStyle = "#8A99A1"; ctx.textAlign = "center";
    for (let v = 40; v <= 120; v += 10) { ctx.beginPath(); ctx.moveTo(X(v), T); ctx.lineTo(X(v), T + PH); ctx.stroke(); ctx.fillText(v, X(v), T + PH + 14); }
    ctx.textAlign = "right";
    for (let a = -60; a <= 80; a += 20) { ctx.beginPath(); ctx.moveTo(L, Y(a)); ctx.lineTo(L + PW, Y(a)); ctx.stroke(); ctx.fillText(`${a}°`, L - 5, Y(a) + 3); }
    ctx.strokeStyle = "#9AA9B1"; ctx.beginPath(); ctx.moveTo(L, Y(0)); ctx.lineTo(L + PW, Y(0)); ctx.stroke();
    ctx.textAlign = "center"; ctx.fillStyle = "#6B7C85"; ctx.fillText("타구 속도 (mph)", L + PW / 2, T + PH + 30);
    ctx.save(); ctx.translate(11, T + PH / 2); ctx.rotate(-Math.PI / 2); ctx.fillText("발사각", 0, 0); ctx.restore();
    // 배럴 영역 윤곽
    const bands = barrelBands(BARREL_ZONE);
    if (bands.length) {
      ctx.beginPath();
      bands.forEach((b, i) => { i ? ctx.lineTo(X(b.v), Y(b.hi)) : ctx.moveTo(X(b.v), Y(b.hi)); ctx.lineTo(X(b.v + 1), Y(b.hi)); });
      [...bands].reverse().forEach((b) => { ctx.lineTo(X(b.v + 1), Y(b.lo)); ctx.lineTo(X(b.v), Y(b.lo)); });
      ctx.closePath(); ctx.fillStyle = "rgba(198,40,40,.10)"; ctx.fill();
      ctx.strokeStyle = "#C62828"; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.2; ctx.stroke(); ctx.setLineDash([]);
    }
    ctx.strokeStyle = "#E8892B"; ctx.setLineDash([2, 3]); ctx.lineWidth = 1.2; ctx.beginPath(); ctx.moveTo(X(HARD_HIT_MPH), T); ctx.lineTo(X(HARD_HIT_MPH), T + PH); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle = "#E8892B"; ctx.textAlign = "left"; ctx.fillText(`${HARD_HIT_MPH}mph`, X(HARD_HIT_MPH) + 4, T + 11);
    for (const q of data.pts) {
      ctx.beginPath(); ctx.arc(X(Math.min(vmax, Math.max(vmin, q.ev))), Y(Math.min(amax, Math.max(amin, q.la))), 3.4, 0, 7);
      ctx.fillStyle = BB_COLOR[q.kind] + (q.kind === "other" ? "99" : "CC"); ctx.fill(); ctx.strokeStyle = "rgba(255,255,255,.8)"; ctx.lineWidth = .8; ctx.stroke();
    }
  }, [data]);
  if (!d || !data || data.pts.length < 30) return null;
  const c = data.count;
  return (
    <div style={{ marginTop: 12 }}>
      <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-dim)", borderBottom: "1px solid #E5E8EB", paddingBottom: 3, marginBottom: 6 }}>
        타구 속도 × 발사각 <span style={{ fontWeight: 400, color: "var(--text-faint)" }}>({year} 시즌)</span>
      </div>
      <canvas ref={ref} style={{ display: "block", width: "100%", maxWidth: 560, height: "auto", margin: "0 auto", aspectRatio: "560 / 380" }} />
      <div style={{ display: "flex", gap: 14, justifyContent: "center", flexWrap: "wrap", fontSize: 11.5, color: "var(--text-dim)", marginTop: 4 }}>
        {[["barrel", "배럴 타구", c.barrel], ["hard", "강한 타구", c.hard], ["other", "그 외", c.other]].map(([kind, label, n]) => (
          <span key={kind}><span style={{ display: "inline-block", width: 9, height: 9, borderRadius: "50%", background: BB_COLOR[kind], marginRight: 4 }} />{label} {n}</span>
        ))}
      </div>
    </div>
  );
}
function SavantCard({ role, group, sel, isCurrent, onReset, pool, onPick, defaultSeason }) {
  const id = sel?.id ? String(sel.id) : null;
  const table = group === "hitting" ? SAVANT_BATTER : SAVANT_PITCHER;
  const byYear = id ? table[id] : null;
  const usageYears = group === "pitching" && id && PITCHER_USAGE_SEASON[id] ? Object.keys(PITCHER_USAGE_SEASON[id]) : [];
  const years = [...new Set([...(byYear ? Object.keys(byYear) : []), ...usageYears])].map(Number).sort((a, b) => b - a);
  const [year, setYear] = useState(null);
  useEffect(() => { setYear(null); }, [id]);
  const y = year && years.includes(year) ? year : (years[0] ?? null);
  const info = useUnknownInfo(id).info;
  const [imgOk, setImgOk] = useState(true);
  useEffect(() => { setImgOk(true); }, [id]);
  const seasonUsage = group === "pitching" && id && y ? PITCHER_USAGE_SEASON[id]?.[String(y)] : null;
  const usage = group !== "pitching" || !id ? null
    : seasonUsage ? { L: seasonUsage.L?.mix || {}, R: seasonUsage.R?.mix || {}, nL: seasonUsage.L?.n, nR: seasonUsage.R?.n, season: y }
    : pitchUsageBySide(id);
  const tableEmpty = Object.keys(table).length === 0;
  const hand = group === "hitting" ? (info?.bats || sel?.player?.bats) : (info?.throws || sel?.player?.throws);
  return (
    <div className="card" style={{ padding: 14, minWidth: 0 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, marginBottom: 8 }}>
        <span style={{ fontSize: 11, fontWeight: 700, color: group === "hitting" ? "var(--accent)" : "#D9480F" }}>{role}{isCurrent ? " · 현재" : " · 직접 선택"}</span>
        <span style={{ display: "flex", alignItems: "center", gap: 6 }}>
          {years.length > 0 && (
            <select value={y || ""} onChange={(e) => setYear(Number(e.target.value))} title="시즌 선택 (기록·구종 비율·퍼센타일에 모두 적용)" style={{ fontSize: 11.5, border: "1px solid #D1D6DB", borderRadius: 4, padding: "1px 4px", background: "#fff" }}>
              {years.map((yy) => <option key={yy} value={yy}>{yy} 시즌</option>)}
            </select>
          )}
          {!isCurrent && <button onClick={onReset} className="tab-btn" style={{ fontSize: 11, padding: "2px 8px", borderRadius: 6, border: "1px solid #D1D6DB", background: "transparent", color: "var(--text-dim)" }}>현재 선수로</button>}
        </span>
      </div>
      <PlayerPicker pool={pool} onAdd={onPick} placeholder={group === "hitting" ? "다른 타자 검색" : "다른 투수 검색"} statLabel={group === "hitting" ? "xwOBA" : "허용 xwOBA"} />
      {!id ? (
        <div style={{ fontSize: 12, color: "var(--text-faint)", padding: "16px 0" }}>
          {group === "hitting" ? "경기를 불러오면 타석의 타자가 자동으로 표시됩니다." : "경기를 불러오면 마운드의 투수가 자동으로 표시됩니다."} 위에서 선수를 직접 검색할 수도 있습니다.
        </div>
      ) : (
        <>
          <div style={{ display: "flex", gap: 12, alignItems: "center", marginTop: 12 }}>
            {imgOk ? <img src={headshotUrl(id)} alt="" onError={() => setImgOk(false)} style={{ width: 64, height: 64, borderRadius: 32, objectFit: "cover", background: "#EEF1F3", flexShrink: 0 }} /> : <div style={{ width: 64, height: 64, borderRadius: 32, background: "#EEF1F3", flexShrink: 0 }} />}
            <div style={{ minWidth: 0 }}>
              <div style={{ fontSize: 17, fontWeight: 700 }}>{flipName(sel.name)}</div>
              <div style={{ fontSize: 12, color: "var(--text-dim)" }}>
                {[info?.pos || (sel.player ? playerTag(sel.player) : null), sel.player?.team, hand ? (group === "hitting" ? `타 ${hand}` : `투 ${hand}`) : null].filter(Boolean).join(" · ")}
              </div>
            </div>
          </div>
          <div style={{ marginTop: 12 }}>
            <SeasonStatsBox id={id} group={group} season={y || defaultSeason} name="" />
          </div>
          {usage && (usage.L && Object.keys(usage.L).length > 0 || usage.R && Object.keys(usage.R).length > 0) && (
            <div style={{ marginTop: 12 }}>
              <div style={{ fontSize: 11.5, fontWeight: 700, color: "var(--text-dim)", borderBottom: "1px solid #E5E8EB", paddingBottom: 3, marginBottom: 5 }}>구종 비율 <span style={{ fontWeight: 400, color: "var(--text-faint)" }}>{usage.season ? `(${usage.season} 시즌)` : "(최근 시즌 가중 · 시즌별 데이터 없음)"}</span></div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
                {[["L", "vs 좌타"], ["R", "vs 우타"]].map(([side, label]) => (
                  <div key={side}>
                    <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginBottom: 2 }}>{label}{usage["n" + side] != null ? ` · ${usage["n" + side]}구` : ""}</div>
                    {Object.entries(usage[side] || {}).filter(([, v]) => v >= 0.02).sort((a, b) => b[1] - a[1]).map(([t, v]) => (
                      <div key={t} style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 11.5, height: 18 }}>
                        <span style={{ width: 54, color: "var(--text-dim)" }}>{PITCH_NAMES_KR[t] || t}</span>
                        <div style={{ flex: 1, height: 8, background: "#EEF1F3", borderRadius: 4 }}><div style={{ width: `${Math.min(100, v * 100)}%`, height: "100%", background: "#868E96", borderRadius: 4 }} /></div>
                        <span className="mono" style={{ width: 34, textAlign: "right", color: "var(--text-dim)" }}>{Math.round(v * 100)}%</span>
                      </div>
                    ))}
                  </div>
                ))}
              </div>
            </div>
          )}
          {group === "hitting" && id && y ? <BatterSwingMaps id={id} year={y} /> : null}
          {group === "hitting" && id && y ? <BattedBallChart id={id} year={y} /> : null}
          {group === "pitching" && id && y ? <PitchHeatmaps id={id} year={y} /> : null}
          {group === "pitching" && id && y ? <PitchMovement id={id} year={y} /> : null}
          <div style={{ marginTop: 14, display: "flex", alignItems: "center", justifyContent: "space-between" }}>
            <span style={{ fontSize: 12, fontWeight: 700 }}>Savant 퍼센타일</span>
            {y ? <span style={{ fontSize: 11.5, color: "var(--text-faint)" }}>{y} 시즌</span> : null}
          </div>
          {y ? <PercentileBars group={group} data={byYear[String(y)]} /> : (
            <div style={{ fontSize: 12, color: "var(--text-faint)", padding: "8px 0", lineHeight: 1.6 }}>
              {tableEmpty ? "퍼센타일 데이터 파일이 비어 있습니다. data-pipeline 에서 23a_savant_percentiles.py → 24_build_app_data.py --write 를 실행하세요."
                : "이 선수의 Savant 퍼센타일이 없습니다 (타석·투구 수가 자격 기준 미달이거나 해당 시즌에 뛰지 않음)."}
            </div>
          )}
        </>
      )}
    </div>
  );
}
function SavantTab({ currentBatter, unknownBatter, currentPitcher, unknownOnMound, selBat, setSelBat, selPit, setSelPit, defaultSeason }) {
  const curBat = currentBatter ? { id: rawId(currentBatter), name: currentBatter.name, player: currentBatter } : unknownBatter ? { id: String(unknownBatter.id), name: unknownBatter.name } : null;
  const curPit = currentPitcher ? { id: rawId(currentPitcher), name: currentPitcher.name, player: currentPitcher } : unknownOnMound?.id ? { id: String(unknownOnMound.id), name: unknownOnMound.name } : null;
  const pick = (setter) => (p) => setter({ id: rawId(p), name: p.name, player: p });
  return (
    <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(340px, 1fr))", gap: 16, alignItems: "start" }}>
      <SavantCard role="타자" group="hitting" sel={selBat || curBat} isCurrent={!selBat} onReset={() => setSelBat(null)} pool={BATTERS} onPick={pick(setSelBat)} defaultSeason={defaultSeason} />
      <SavantCard role="투수" group="pitching" sel={selPit || curPit} isCurrent={!selPit} onReset={() => setSelPit(null)} pool={PITCHERS} onPick={pick(setSelPit)} defaultSeason={defaultSeason} />
    </div>
  );
}
// 스플릿 칸(보정 전 실제 기록)
function splitCell(label, sub, st, paUnit = "타석", totalPa = null, totalMin = 0) {
  const rawX = st ? (st.rawXwoba ?? st.xwoba) : null;
  return (
    <div style={{ flex: 1, textAlign: "center", minWidth: 0 }}>
      <div className="mono headline" style={{ fontSize: 16, color: "var(--text)" }}>{rawX != null ? fmt(rawX) : "-"}</div>
      <div style={{ fontSize: 11, color: "var(--text-faint)" }}>{label}</div>
      <div className="mono" style={{ fontSize: 10.5, color: "var(--text-faint)", marginTop: 2 }}>
        {st ? `${st.pa}${paUnit}` : sub}
        {st && (st.lowSample || (totalPa != null && totalPa < totalMin)) && (
          <>
            {" · "}
            <span style={{ color: "#B45309", fontWeight: 700 }}>표본 적음{totalPa != null && totalPa < totalMin ? ` (전체 ${totalPa}타석)` : ""}</span>
          </>
        )}
      </div>
    </div>
  );
}
function MatchupPanel({ mode, currentBatter, currentPitcher, leagueAvg, effectiveSit, currentLineupSlot, season, unknownBatter = null, unknownPitcher = null, projX = null }) {
  const [showDetail, setShowDetail] = useState(false);
  // 한쪽이 앱 데이터에 없는 선수면 그 선수의 투타 손만 MLB API에서 가져와, 상대(데이터 있는 쪽)의 손 상대 기록을 보여줌
  const unkOpp = !currentBatter && unknownBatter?.id && currentPitcher ? { id: unknownBatter.id, kind: "batter" }
    : !currentPitcher && unknownPitcher?.id && currentBatter ? { id: unknownPitcher.id, kind: "pitcher" } : null;
  const uHandR = useUnknownInfo(unkOpp?.id || null);
  let unkNode = null;   // 데이터 있는 쪽 선수의 '데이터 없는 상대 손' 기준 기록 (그 선수 이름 아래에 표시)
  if (unkOpp) {
    const hi = uHandR.info;
    let body = null;
    if (unkOpp.kind === "pitcher") {
      const th = hi?.throws;
      body = th ? splitCell(`${th === "R" ? "우투" : "좌투"} 상대 xwOBA`, "기록 없음", shrinkSplit(currentBatter.splits?.[th], currentBatter), "타석", currentBatter.pa ?? null, LOW_PROFILE_PA.batter) : null;
    } else {
      const bt = hi?.bats;
      const side = bt === "S" ? (currentPitcher.throws === "L" ? "R" : "L") : bt;
      body = side ? splitCell(`${side === "R" ? "우타" : "좌타"} 상대 허용 xwOBA`, "기록 없음", shrinkSplit(currentPitcher.splits?.[side], currentPitcher), "타석 상대", currentPitcher.pa ?? null, LOW_PROFILE_PA.pitcher) : null;
    }
    unkNode = <div style={{ flex: 1, minWidth: 0 }}>{body || <div style={{ fontSize: 11, color: "var(--text-faint)" }}>{uHandR.err ? "상대 선수의 투타 손을 불러오지 못했습니다" : "상대 선수의 투타 손을 불러오는 중…"}</div>}</div>;
  }
  // 현재 타석 카드에는 '예상' 값이 아니라 타자 본인의 xwOBA(최근 시즌 가중)를 표시 — 예상 xwOBA는 교체 검토 카드에서 보여줌
  const batterXw = currentBatter ? (BATTER_PROFILE2[rawId(currentBatter)]?.xwobaOverall ?? overallRate(currentBatter)) : null;
  return (
    <div className="card" style={{ padding: 16 }}>
      <div className="headline" style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 10 }}>현재 타석</div>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
        <div style={{ textAlign: "center", flex: 1 }}>
          <div style={{ fontSize: 11, color: "var(--text-faint)" }}>타자{mode === "offense" ? " (우리)" : " (상대)"}</div>
          <div style={{ fontWeight: 600, fontSize: 14 }}>
            {currentBatter?.name || unknownBatter?.name || "미지정"}
            {!currentBatter && unknownBatter && <span style={{ fontSize: 11, fontWeight: 600, color: "var(--bad)", marginLeft: 5 }}>데이터 없음</span>}
            {currentBatter && <span className="mono" style={{ fontSize: 11, fontWeight: 500, color: "var(--text-faint)", marginLeft: 5 }}>({currentBatter.bats === "S" ? "스위치" : currentBatter.bats === "L" ? "좌타" : "우타"}{currentLineupSlot ? ` · ${currentLineupSlot}번타자` : ""})</span>}
          </div>
        </div>
        <span className="mono" style={{ color: "var(--text-faint)", padding: "0 10px", fontSize: 12, }}>VS</span>
        <div style={{ textAlign: "center", flex: 1 }}>
          <div style={{ fontSize: 11, color: "var(--text-faint)" }}>투수{mode === "defense" ? " (우리)" : " (상대)"}</div>
          <div style={{ fontWeight: 600, fontSize: 14 }}>
            {currentPitcher?.name || unknownPitcher?.name || "미지정"}
            {!currentPitcher && unknownPitcher && <span style={{ fontSize: 11, fontWeight: 600, color: "var(--bad)", marginLeft: 5 }}>데이터 없음</span>}
            {currentPitcher && <span className="mono" style={{ fontSize: 11, fontWeight: 500, color: "var(--text-faint)", marginLeft: 5 }}>({currentPitcher.throws === "L" ? "좌투" : "우투"})</span>}
          </div>
          {currentPitcher && currentBatter && effectiveSit?.faceCountToday > 1 && (
            <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginTop: 2 }}>이 타자 오늘 {effectiveSit.faceCountToday}번째 상대</div>
          )}
        </div>
      </div>
      {currentBatter && currentPitcher ? (() => {
        // 이 매치업에 해당하는 스플릿: 타자의 '상대 투수 손' xwOBA, 투수의 '상대 타자 타석 방향' 허용 xwOBA
        const side = effectiveBatSide(currentBatter, currentPitcher.throws);
        const bS = shrinkSplit(currentBatter.splits?.[currentPitcher.throws], currentBatter);
        const pS = shrinkSplit(currentPitcher.splits?.[side], currentPitcher);
        const handKr = currentPitcher.throws === "R" ? "우투" : "좌투";
        const sideKr = side === "R" ? "우타" : "좌타";
        // 스플릿 칸은 보정 전 '실제 기록'을 보여주고, 크게 보이는 값은 스플릿+모델을 합친 예상 xwOBA(투구수·오늘 폼 등 반영 후, 교체 검토 카드와 같은 값)
        const cell = splitCell;
        return (
          <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid #F1F3F5" }}>
            <div style={{ textAlign: "center" }}>
              <div className="mono headline" style={{ fontSize: 28, color: "var(--accent)" }}>{projX != null ? fmt(projX) : "-"}</div>
              <div style={{ fontSize: 11.5, color: "var(--text-dim)", fontWeight: 600 }}>{mode === "defense" ? "예상 허용 xwOBA" : "예상 xwOBA"}</div>
              {leagueAvg != null && (
                <div style={{ fontSize: 11, color: "var(--text-faint)", marginTop: 2 }}>
                  리그 평균 xwOBA <span className="mono" style={{ color: "var(--text-dim)", fontWeight: 600 }}>{fmt(leagueAvg)}</span>
                </div>
              )}
            </div>
            <div style={{ display: "flex", gap: 12, marginTop: 12, paddingTop: 10, borderTop: "1px solid #F1F3F5", }}>
              {cell(`타자 ${handKr} 상대 xwOBA`, "기록 없음", bS, "타석", currentBatter.pa ?? null, LOW_PROFILE_PA.batter)}
              {cell(`투수 ${sideKr} 상대 허용 xwOBA`, "기록 없음", pS, "타석 상대", currentPitcher.pa ?? null, LOW_PROFILE_PA.pitcher)}
            </div>
          </div>
        );
      })() : unkOpp ? (
        <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid #F1F3F5" }}>
          <div style={{ display: "flex", gap: 12, alignItems: "flex-start" }}>
            {unkOpp.kind === "pitcher" ? unkNode : <div style={{ flex: 1 }} />}
            {unkOpp.kind === "batter" ? unkNode : <div style={{ flex: 1 }} />}
          </div>
        </div>
      ) : currentBatter && batterXw != null && (
        <div style={{ marginTop: 14, paddingTop: 12, borderTop: "1px solid #F1F3F5" }}>
          <div style={{ display: "flex", gap: 12 }}>
            <div style={{ flex: 1, textAlign: "center", minWidth: 0 }}>
              <div className="mono headline" style={{ fontSize: 28, color: "var(--accent)" }}>{fmt(batterXw)}</div>
              <div style={{ fontSize: 11, color: "var(--text-faint)" }}>타자 xwOBA</div>
              {leagueAvg != null && (
                <div className="mono" style={{ fontSize: 10.5, color: "var(--text-dim)", marginTop: 2 }}>평균 대비 {batterXw - leagueAvg >= 0 ? "+" : "−"}{Math.abs(batterXw - leagueAvg).toFixed(3)}</div>
              )}
            </div>
            <div style={{ flex: 1 }} />
          </div>
          {leagueAvg != null && (
            <div style={{ fontSize: 11, color: "var(--text-faint)", marginTop: 6, textAlign: "center" }}>
              리그 평균 xwOBA <span className="mono" style={{ color: "var(--text-dim)", fontWeight: 600 }}>{fmt(leagueAvg)}</span>
            </div>
          )}
        </div>
      )}
      {(currentBatter || currentPitcher || unknownBatter?.id || unknownPitcher?.id) && (
        <div style={{ display: "flex", gap: 10, marginTop: 10, paddingTop: 10, borderTop: "1px solid #F1F3F5", alignItems: "stretch", flexWrap: "wrap" }}>
          {currentBatter ? <SeasonStatsBox id={rawId(currentBatter)} group="hitting" season={season} name={currentBatter.name.split(",")[0]} />
            : unknownBatter?.id ? <SeasonStatsBox unknown id={unknownBatter.id} group="hitting" season={season} name={shortName(unknownBatter.name)} /> : <div style={{ flex: "1 1 300px", minWidth: 0 }} />}
          {currentPitcher ? <SeasonStatsBox id={rawId(currentPitcher)} group="pitching" season={season} name={currentPitcher.name.split(",")[0]} />
            : unknownPitcher?.id ? <SeasonStatsBox unknown id={unknownPitcher.id} group="pitching" season={season} name={shortName(unknownPitcher.name)} /> : <div style={{ flex: "1 1 300px", minWidth: 0 }} />}
        </div>
      )}
      {currentBatter && <SprayRow batter={currentBatter} />}
      {currentBatter && currentPitcher && (
        <div style={{ marginTop: 12, paddingTop: 10, borderTop: "1px solid #F1F3F5" }}>
          <button onClick={() => setShowDetail(v => !v)} className="tab-btn"
            style={{ width: "100%", padding: "6px 0", borderRadius: 8, fontSize: 12, border: "1px solid #D1D6DB", background: "#FFFFFF", color: "var(--text-dim)", cursor: "pointer" }}>
            {showDetail ? "구종·존별 상성 접기 ▲" : "구종·존별 상성 보기 ▼"}
          </button>
          {showDetail && <PitchZoneDetail mode={mode} batter={currentBatter} pitcher={currentPitcher} leagueAvg={leagueAvg} />}
        </div>
      )}
    </div>
  );
}
// 스트라이크 존 그림 (포수 시점): 가운데 3x3 = 존 1~9, 바깥 네 모서리 = 존 11~14(11 좌상·12 우상·13 좌하·14 우하)
function ZoneGrid({ title, values, kind, leagueAvg, mode }) {
  const S = 150, pad = 8, inner = 90, cell = inner / 3;
  const ox = pad, oy = pad, half = (S - pad * 2) / 2, ix = (S - inner) / 2, iy = (S - inner) / 2;
  const maxUse = kind === "use" ? Math.max(0.0001, ...Object.values(values)) : 1;
  const fill = (v) => {
    if (v == null) return "#F1F3F5";
    if (kind === "use") return `rgba(51,102,255,${(0.08 + 0.62 * (v / maxUse)).toFixed(2)})`;
    if (leagueAvg == null) return "#F1F3F5";
    const d = v - leagueAvg;
    const good = (d > 0) === (mode === "offense");
    const a = Math.min(Math.abs(d) / 0.1, 1) * 0.6 + 0.08;
    return good ? `rgba(43,138,62,${a.toFixed(2)})` : `rgba(201,42,42,${a.toFixed(2)})`;
  };
  const label = (v) => v == null ? "–" : kind === "use" ? `${Math.round(v * 100)}` : fmt(v).replace(/^0?/, "");
  const outer = { "11": [ox, oy], "12": [ox + half, oy], "13": [ox, oy + half], "14": [ox + half, oy + half] };
  const innerPos = (z) => { const n = Number(z) - 1; return [ix + (n % 3) * cell, iy + Math.floor(n / 3) * cell]; };
  return (
    <div style={{ textAlign: "center" }}>
      <div style={{ fontSize: 11, color: "var(--text-dim)", fontWeight: 600, marginBottom: 2 }}>{title}</div>
      <svg viewBox={`0 0 ${S} ${S}`} width="100%" style={{ maxWidth: 170 }}>
        {Object.entries(outer).map(([z, [x, y]]) => {
          // 바깥 구역은 스트라이크존(가운데 3x3)을 뺀 ㄱ자 모양으로 그림 — 존 안쪽과 겹쳐 보이지 않게
          const ex = x + half, ey = y + half, ixe = ix + inner, iye = iy + inner;
          const pts = {
            "11": [[x, y], [ex, y], [ex, iy], [ix, iy], [ix, ey], [x, ey]],
            "12": [[x, y], [ex, y], [ex, ey], [ixe, ey], [ixe, iy], [x, iy]],
            "13": [[x, y], [ix, y], [ix, iye], [ex, iye], [ex, ey], [x, ey]],
            "14": [[ixe, y], [ex, y], [ex, ey], [x, ey], [x, iye], [ixe, iye]],
          }[z];
          return (
            <g key={z}>
              <polygon points={pts.map(q => q.join(",")).join(" ")} fill={fill(values[z])} stroke="#CED4DA" strokeWidth="0.8" />
              <text x={z === "11" || z === "13" ? x + 11 : ex - 11} y={z === "11" || z === "12" ? y + 14 : ey - 8} textAnchor="middle" fontSize="9" fill="#495057">{label(values[z])}</text>
            </g>
          );
        })}
        {[1, 2, 3, 4, 5, 6, 7, 8, 9].map(z => {
          const [x, y] = innerPos(z);
          return (
            <g key={z}>
              <rect x={x} y={y} width={cell} height={cell} fill={fill(values[String(z)])} stroke="#495057" strokeWidth="0.9" />
              <text x={x + cell / 2} y={y + cell / 2 + 3.5} textAnchor="middle" fontSize="10" fontWeight="600" fill="#212529">{label(values[String(z)])}</text>
            </g>
          );
        })}
        <rect x={ix} y={iy} width={inner} height={inner} fill="none" stroke="#212529" strokeWidth="1.8" />
      </svg>
      <div style={{ fontSize: 9.5, color: "var(--text-faint)" }}>굵은 테두리 안 = 스트라이크존(1~9) · 바깥 = 11~14</div>
    </div>
  );
}
// 현재 타석의 타자 × 투수: 투수가 구종/존을 얼마나 쓰는지(구사율)와 그 구종·존에서 타자의 실제 xwOBA를 나란히 보여줌
// 색은 항상 '우리 팀 입장' 기준 — 초록=우리에게 유리, 빨강=불리 (공격이면 타자 성적이 높을수록 유리, 수비면 반대)
function PitchZoneDetail({ mode, batter, pitcher, leagueAvg }) {
  const arsenal = PITCHER_ARSENAL[rawId(pitcher)] || {};
  const bPitch = BATTER_PITCHTYPE[rawId(batter)] || {};
  const pZone = PITCHER_ZONE[rawId(pitcher)] || {};
  const bZone = BATTER_ZONE[rawId(batter)] || {};
  const norm = (m) => { const o = {}; for (const [k, v] of Object.entries(m)) { const key = String(parseInt(k, 10)); o[key] = (o[key] || 0) + v; } return o; };
  const zoneUse = norm(pZone), zoneBat = norm(bZone);
  const colorFor = (v) => {
    if (v == null || leagueAvg == null) return "var(--text-faint)";
    const d = v - leagueAvg;
    if (Math.abs(d) < 0.03) return "var(--text)";
    return (d > 0) === (mode === "offense") ? "#2B8A3E" : "#C92A2A";
  };
  const pitchRows = Object.entries(arsenal).filter(([, u]) => u >= 0.05).sort((a, b) => b[1] - a[1]);
  const Row = ({ name, use, v }) => (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 56px 64px", gap: 6, fontSize: 11.5, padding: "3px 0", alignItems: "center" }}>
      <span style={{ color: "var(--text-dim)" }}>{name}</span>
      <span className="mono" style={{ textAlign: "right", color: "var(--text-faint)" }}>{Math.round(use * 100)}%</span>
      <span className="mono" style={{ textAlign: "right", fontWeight: 600, color: colorFor(v) }}>{v != null ? fmt(v) : "기록 없음"}</span>
    </div>
  );
  const Head = ({ title }) => (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 56px 64px", gap: 6, fontSize: 10.5, color: "var(--text-faint)", margin: "10px 0 2px" }}>
      <span style={{ fontWeight: 600 }}>{title}</span><span style={{ textAlign: "right" }}>투수 구사율</span><span style={{ textAlign: "right" }}>타자 xwOBA</span>
    </div>
  );
  const weighted = (use, bat) => {
    let sc = 0, tot = 0;
    for (const [k, u] of Object.entries(use)) { if (bat[k] != null) { sc += u * bat[k]; tot += u; } }
    return tot >= 0.3 ? sc / tot : null;
  };
  const pitchW = weighted(arsenal, bPitch), zoneW = weighted(zoneUse, zoneBat);
  return (
    <div style={{ marginTop: 6 }}>
      <Head title="구종별" />
      {pitchRows.length === 0 && <div style={{ fontSize: 11, color: "var(--text-faint)" }}>투수 구종 데이터가 없습니다</div>}
      {pitchRows.map(([pt, u]) => <Row key={pt} name={`${PITCH_NAMES_KR[pt] || pt} (${pt})`} use={u} v={bPitch[pt] ?? null} />)}
      {pitchW != null && <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginTop: 2 }}>기록 있는 구종의 구사율 가중평균 <span className="mono" style={{ color: colorFor(pitchW), fontWeight: 600 }}>{fmt(pitchW)}</span></div>}
      <div style={{ fontSize: 10.5, color: "var(--text-faint)", fontWeight: 600, margin: "12px 0 4px" }}>존(투구 코스)별 · 포수 시점</div>
      {Object.keys(zoneUse).length === 0
        ? <div style={{ fontSize: 11, color: "var(--text-faint)" }}>투수 존 데이터가 없습니다</div>
        : (
          <div style={{ display: "flex", gap: 8, justifyContent: "space-around", flexWrap: "wrap" }}>
            <ZoneGrid title="투수 구사율(%)" values={zoneUse} kind="use" leagueAvg={leagueAvg} mode={mode} />
            <ZoneGrid title="타자 존별 xwOBA" values={zoneBat} kind="xwoba" leagueAvg={leagueAvg} mode={mode} />
          </div>
        )}
      {zoneW != null && <div style={{ fontSize: 10.5, color: "var(--text-faint)", marginTop: 4 }}>기록 있는 존의 구사율 가중평균 <span className="mono" style={{ color: colorFor(zoneW), fontWeight: 600 }}>{fmt(zoneW)}</span></div>}
    </div>
  );
}
function StrategyPanel({ mode, sit, myBench, fielding, currentPitcher, currentBatter, lv, onPinchRun, onDefenseSub, onRecs, onFlags }) {
  const suggestions = useMemo(() => {
    const list = [];
    // 대주자·대수비 제안은 실제 교체가 몰리는 시점에만 띄움 (32번 백테스트: 속도·수비 계수 차이만으로는 실제 교체와 무관, 후반 접전·리드 상황에서 집중)
    const lateClose = sit.inning >= 7 && Math.abs(sit.scoreUs - sit.scoreThem) <= 2;
    const lateLead = sit.inning >= 7 && sit.scoreUs - sit.scoreThem >= 1 && sit.scoreUs - sit.scoreThem <= 3;
    const important = !!lv && lv.score >= 10;
    const worthConsider = !!lv && lv.score >= 8;   // 대주자 '고려'는 8점 이상, 대수비 '고려'는 10점 이상에서만 표시   // 대주자는 상황 중요도 10점 이상(LI 2.5 이상)이면 추천(확정 버튼 포함), 8~9점이면 "고려", 8점 미만이면 표시하지 않음. 대수비는 10점 이상일 때만 "고려" 문구로 표시(추천·확정 없음, 위 참고)
    const spot = `${sit.inning}회 ${lateClose ? "접전" : "리드 중"} · 상황 중요도 ${lv?.level}`;
    if (mode === "offense" && lateClose) {
      for (const [key, label] of [["runner1", "1루"], ["runner2", "2루"]]) {
        const r = sit[key];
        if (!r) continue;
        const curSpd = SPRINT_SPEED[rawId(r)];
        if (curSpd == null) continue;
        const faster = myBench.map(p => ({ p, spd: SPRINT_SPEED[rawId(p)] }))
          .filter(x => x.spd != null && x.spd > curSpd + 3).sort((a, b) => b.spd - a.spd)[0];
        if (faster && worthConsider) list.push(important
          ? { rec: "대주자 추천", text: `${spot}. ${label} 주자 ${r.name}(${curSpd.toFixed(1)}ft/s)보다 ${faster.p.name}(${faster.spd.toFixed(1)}ft/s)가 ${(faster.spd - curSpd).toFixed(1)}ft/s 빨라 대주자 기용을 추천합니다.`, act: { label: "확정", kind: "pinch", base: key === "runner1" ? "first" : "second", id: faster.p.id, from: r.name, to: faster.p.name, fn: () => onPinchRun && onPinchRun(key === "runner1" ? "first" : "second", faster.p) } }
          : { text: `${label} 주자 ${r.name}(${curSpd.toFixed(1)}ft/s) → 대주자 ${faster.p.name}(${faster.spd.toFixed(1)}ft/s) 고려`, dock: { title: "대주자 고려", text: `${label} ${r.name} → ${faster.p.name}` } });
        if (faster && worthConsider) list[list.length - 1].flag = { kind: "run", key: `run:${rawId(r)}`, label: `${label} 주자`, curName: r.name.split(",")[0], bestName: faster.p.name.split(",")[0] };
      }
    }
    // 이 포지션을 소화할 수 없는 선수가 필드에 있으면(수비 기록 없음) 상황과 무관하게 소화 가능한 벤치 선수로 대수비 추천
    const misplaced = new Set();
    if (mode === "defense") {
      for (const o of fielding.others) {
        if (!o.player || fielderPositions(o.player).includes(o.pos)) continue;
        const cand = myBench.filter(p => fielderPositions(p).includes(o.pos))
          .map(p => ({ p, f: FIELDER_DEFENSE[rawId(p)]?.[o.pos] ?? 0 })).sort((a, b) => a.f - b.f)[0];
        misplaced.add(o.pos);
        if (!cand) { list.push({ rec: "대수비 불가", alert: true, text: `⚠ 포지션 소화 기록 없음: ${o.player.name.split(",")[0]}(${o.pos})` }); continue; }
        list.push({ rec: "대수비 추천", text: `${o.pos} ${o.player.name}는 이 포지션을 소화한 기록이 없어, 소화 가능한 ${cand.p.name}(수비 계수 ${cand.f.toFixed(3)})로 대수비 교체를 추천합니다.`, act: { label: "확정", kind: "def", pos: o.pos, id: cand.p.id, from: o.player.name, to: cand.p.name, fn: () => onDefenseSub && onDefenseSub(o.pos, cand.p) } });
        list[list.length - 1].flag = { kind: "field", key: `field:${o.pos}:${o.player.id}`, label: o.pos, curName: o.player.name.split(",")[0], bestName: cand.p.name.split(",")[0] };
      }
    }
    if (mode === "defense" && lateLead && important) {
      // 대수비는 지금 타석의 상대 타자가 자주 보내는 방향(전체 타구의 18% 이상, 상위 3곳)의 포지션만 대상
      const spray = currentBatter ? BATTER_SPRAY[rawId(currentBatter)] : null;
      const hot = spray ? SPRAY_LAYOUT.filter(pos => (spray[pos] ?? 0) >= 0.18).sort((a, b) => spray[b] - spray[a]).slice(0, 3) : [];
      for (const o of fielding.others) {
        if (!o.player || !hot.includes(o.pos) || misplaced.has(o.pos)) continue;
        const curFactor = FIELDER_DEFENSE[rawId(o.player)]?.[o.pos];
        const better = myBench.map(p => ({ p, f: FIELDER_DEFENSE[rawId(p)]?.[o.pos] }))
          .filter(x => x.f != null && (curFactor == null || x.f < curFactor - 0.02)).sort((a, b) => a.f - b.f)[0];
        // 대주자와 달리 대수비는 항상 "고려" 문구로만 표시: 수비 계수 차이는 실제 대수비와 무관하고(32번: 개선폭 구간별 대수비율 전 구간 0.3%) 후반 리드 상황이 결정 요인이라 추천·확정 버튼을 두지 않음
        if (better) list.push({ text: `${o.pos} ${o.player.name} → ${better.p.name} 수비 교체 고려 (${curFactor != null ? curFactor.toFixed(3) : "-"} → ${better.f.toFixed(3)}) · 상대 타자의 ${o.pos} 방향 타구 ${Math.round(spray[o.pos] * 100)}%`, dock: { title: "대수비 고려", text: `${o.pos} ${o.player.name} → ${better.p.name}` } });
        if (better) list[list.length - 1].flag = { kind: "field", key: `field:${o.pos}:${o.player.id}`, label: o.pos, curName: o.player.name.split(",")[0], bestName: better.p.name.split(",")[0] };
      }
    }
    return list;
  }, [mode, sit, myBench, fielding, currentBatter, lv?.score, lv?.level]);
  // 추천 항목을 화면 고정 패널(RecommendDock)에도 알림 — 클릭 시점의 최신 상태로 처리하도록 id만 넘김
  useEffect(() => {
    if (!onRecs) return undefined;
    onRecs(suggestions.filter(x => (x.rec && (x.act || x.alert)) || x.dock).map(x => x.dock ? ({ title: x.dock.title, text: x.dock.text, consider: true }) : x.alert ? ({ title: "알림", text: x.text, alert: true }) : ({ title: x.rec.replace(" 추천", ""), text: `${x.act.from} → ${x.act.to}`, label: x.act.label, kind: x.act.kind, base: x.act.base, pos: x.act.pos, id: x.act.id })));
    return () => onRecs([]);
  }, [suggestions]);
  // 교체 비교(리플레이 종료 화면)용: 앱이 검토를 띄운 대주자·대수비 항목
  useEffect(() => {
    if (!onFlags) return undefined;
    onFlags(suggestions.filter(x => x.flag).map(x => x.flag));
    return () => onFlags([]);
  }, [suggestions]);

  if (suggestions.length === 0) return null;
  return (
    <div className="card" style={{ padding: 16 }}>
      <div className="headline" style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 8 }}>전략 제안</div>
      {suggestions.map((s, i) => s.rec ? (
        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12.5, color: "var(--text)", marginTop: 8, padding: "8px 10px", background: "var(--accent-bg)", border: "1px solid var(--accent-border)", borderRadius: 8 }}>
          <span style={{ flex: 1 }}><b style={{ color: "var(--accent)" }}>{s.rec}</b> · {s.text}</span>
          {s.act && <button onClick={s.act.fn} className="tab-btn" style={{ fontSize: 11, padding: "4px 9px", borderRadius: 6, border: "1px solid var(--accent-border)", background: "#FFFFFF", color: "var(--accent)", cursor: "pointer", whiteSpace: "nowrap" }}>{s.act.label}</button>}
        </div>
      ) : (
        <div key={i} style={{ display: "flex", alignItems: "flex-start", gap: 6, fontSize: 12, color: "var(--text-dim)", marginTop: 6 }}>
          <Info size={12} style={{ marginTop: 2, flexShrink: 0, color: "var(--accent)" }} />
          <span>{s.text}</span>
        </div>
      ))}
    </div>
  );
}
// 매치업의 모든 요인을 "강점/약점" 짧은 항목으로 정리 (긴 문장 대신 나열용)
function buildFactorList(current, mode, batter, pitcher, leagueAvg) {
  const items = [];
  const goodForUs = (delta) => (delta >= 0) === (mode === "offense");
  const ourPitcherLabel = mode === "offense" ? "상대 투수" : "투수";
  const ourBatterLabel = mode === "offense" ? "타자" : "상대 타자";
  // 각 요인이 최종 예상 xwOBA를 실제로 얼마나 움직였는지(impact, 부호는 xwOBA 변화 방향 그대로)
  //  - 종합 = (스플릿 + 모델) / 2 이므로 스플릿·모델 요인은 각각 절반(한쪽만 있으면 전부)만 반영됨
  //  - 이후 구장 계수와 상대전적 블렌딩이 곱해지므로 combinedProjection 안에서 더해진 보정치는 그만큼 희석됨
  //  - 투구수·오늘 기록·대타 보정은 그 뒤에 더해지므로 희석 없이 그대로
  const wSplit = current.model ? SPLIT_WEIGHT : 1;
  const wModel = current.split ? 1 - SPLIT_WEIGHT : 1;
  const downScale = (current.park?.factor ?? 1) * (current.bvp ? 1 - current.bvp.weight : 1);
  const agrees = (impact, good) => impact != null && Math.abs(impact) >= 0.0005 && ((impact > 0) === (mode === "offense")) === good;

  // 1. 상대 손 스플릿 — 타자 쪽과 투수 쪽을 둘 다 따로 보여줌 (종합 예상값의 절반이 두 값의 곱으로 정해지므로 양쪽이 다 영향을 줌)
  if (batter && pitcher && current.split?.bSplit?.xwoba != null && current.split?.pSplit?.xwoba != null) {
    const bX = current.split.bSplit.xwoba, pX = current.split.pSplit.xwoba;
    const bDiff = bX - leagueAvg;   // 타자: 높을수록 타자에게 유리
    const pDiff = pX - leagueAvg;   // 투수 허용값: 낮을수록 투수에게 유리
    {
      // 타자(상대 투수 손 기준)·투수(상대 타자 타석 방향 기준) 스플릿을 하나의 항목으로 합침: 영향 = 두 요인 영향의 합
      const handLabel = pitcher.throws === "R" ? "우투" : "좌투";
      const side = effectiveBatSide(batter, pitcher.throws);
      const sideLabel = side === "R" ? "우타" : "좌타";
      const impact = bDiff * (pX / leagueAvg) * wSplit * downScale + pDiff * (bX / leagueAvg) * wSplit * downScale;
      items.push({ label: `손 상대 스플릿 — ${ourBatterLabel} ${handLabel} 상대 xwOBA ${fmt(bX)} · ${ourPitcherLabel} ${sideLabel} 상대 허용 xwOBA ${fmt(pX)}`, magnitude: Math.abs(impact), goodForUs: (impact >= 0) === (mode === "offense"), impact });
    }
  }
  // 2. 상대전적(BvP)
  // '우위/열세'는 리그 평균이 아니라 '상대전적을 반영하기 전 이 매치업의 예상값'과 비교해서 정함 —
  // 그래야 실제로 예상 xwOBA를 올렸는지 내렸는지(impact)와 강점/약점 방향이 어긋나지 않음
  if (current.bvp && current.combinedValue != null && current.bvp.weight < 1) {
    const w = current.bvp.weight;
    const pre = (current.combinedValue - w * current.bvp.xwoba) / (1 - w); // 상대전적 반영 전 예상값
    const impact = w / (1 - w) * (current.bvp.xwoba - current.combinedValue);   // 최종값이 상대전적 때문에 움직인 양
    if (Math.abs(impact) >= 0.0005) {
      const batterEdge = impact > 0;
      items.push({
        label: `상대 전적 ${batterEdge ? "타자 우위" : "투수 우위"} (xwOBA ${fmt(current.bvp.xwoba)}, ${current.bvp.pa}타석 · 반영 전 예상 ${fmt(pre)})`,
        magnitude: Math.abs(impact), goodForUs: batterEdge === (mode === "offense"), impact,
      });
    }
  }
  // 3. 모델 상위 요인 (구종/존 상성 + 실제 수치는 구체적으로, platoon은 상대 손 스플릿과 중복이라 제외)
  if (current.model?.contributions) {
    const bp = batter ? BATTER_PROFILE2[rawId(batter)] : null;
    const pp = pitcher ? PITCHER_PROFILE2[rawId(pitcher)] : null;
    const idxOf = (f) => MODEL_PARAMS.features.indexOf(f);
    const zScore = (f, raw) => {
      const i = idxOf(f);
      return (raw == null || i < 0 || !MODEL_PARAMS.scale[i]) ? null : (raw - MODEL_PARAMS.mean[i]) / MODEL_PARAMS.scale[i];
    };
    const levelWord = (z) => z == null ? null : z > 0.3 ? "높음" : z < -0.3 ? "낮음" : null;
    const meanOf = (f) => { const i = idxOf(f); return i >= 0 ? MODEL_PARAMS.mean[i] : null; }; // 그 피처의 실제 리그 평균(회귀 모델 표준화에 쓰인 값)
    const PAIRS = { p_evallowed: "ev", b_ev: "ev", p_hardhitallowed: "hh" };   // 투수·타자 쌍은 하나의 항목으로 합침
    const pairBuf = { ev: { p: null, b: null }, hh: { p: null, b: null } };
    for (const c of current.model?.contributions || []) {
      if (c.feature === "platoon") continue; // 상대 손 스플릿 항목과 중복
      if (PAIRS[c.feature]) { pairBuf[PAIRS[c.feature]][c.feature.startsWith("p_") ? "p" : "b"] = c; continue; }
      if (Math.abs(c.contrib) < 0.001) continue;
      let label = null;
      let goodForUsOverride = null; // 구속/타구속도/하드히트율/헛스윙율은 실제 야구 상식 방향으로 강약을 판단 (모델 계수 부호 대신)
      if (c.feature === "b_vs_zone" && batter && pitcher) {
        // 모델이 실제로 쓰는 값 = 투수의 투구 코스 분포로 가중한 타자의 코스별 xwOBA 전체. 강점/약점 방향과 영향 수치를 모두 이 값 기준으로 통일
        // (예전에는 '가장 자주 던지는 한 코스'의 값으로만 방향을 정해서, 모델이 실제로 반영한 값과 어긋나는 경우가 있었음)
        const pZone = PITCHER_ZONE[rawId(pitcher)];
        const zoneMap = BATTER_ZONE[rawId(batter)];
        const bz = categoryScore(zoneMap, pZone, bp?.xwobaOverall);
        if (bz == null) continue;
        const top = pZone ? Object.entries(pZone).sort((a, b) => b[1] - a[1])[0] : null;
        const zoneKey = top ? String(parseInt(top[0], 10)) : null; // "13.0" 같은 소수점 형태로 와도 항상 깔끔한 정수 문자열로 정규화
        const v = zoneKey ? zoneMap?.[zoneKey] : null;
        const zoneLabel = zoneKey ? (ZONE_LABELS[zoneKey] || `존 ${zoneKey}`) : null;
        label = `${ourBatterLabel} 투구 코스 분포 가중 xwOBA ${fmt(bz)}` + (v != null ? ` (주 공략 ${zoneLabel} ${fmt(v)})` : "");
        goodForUsOverride = (c.contrib > 0) === (mode === "offense"); // 이 피처의 계수는 +라서, 평균보다 높은 값 = 타자에게 유리
      } else if (c.feature === "b_vs_arsenal" && pitcher) {
        // 모델이 쓰는 값 = 투수의 구종 구성으로 가중한 타자의 구종별 xwOBA 전체. 결정구는 참고용 부가 정보로 함께 표시
        const arsenal = PITCHER_ARSENAL[rawId(pitcher)];
        const pitchtype = batter ? BATTER_PITCHTYPE[rawId(batter)] : null;
        const ba = categoryScore(pitchtype, arsenal, bp?.xwobaOverall);
        if (ba == null) continue;
        // 주무기 = 결정구(2스트라이크에서 가장 많이 던진 구종). 결정구 데이터가 없는 투수만 최다 투구 구종으로 대체
        const fin = PITCHER_FINISHER[rawId(pitcher)];
        const top = fin ? [fin.pt, fin.share] : (arsenal ? Object.entries(arsenal).sort((a, b) => b[1] - a[1])[0] : null);
        const va = top ? pitchtype?.[top[0]] : null;
        const pct = top && top[1] != null ? Math.round(top[1] * 100) : null;
        label = `${ourBatterLabel} 구종 구성 가중 xwOBA ${fmt(ba)}`
          + (va != null && top ? ` (${ourPitcherLabel} ${fin ? "결정구" : "주무기"} ${top[0]}${pct != null ? (fin ? `·2스트라이크 ${pct}%` : `·${pct}%`) : ""} 상대 ${fmt(va)})` : "");
        goodForUsOverride = (c.contrib > 0) === (mode === "offense"); // 이 피처의 계수는 +
      } else if (c.feature === "p_velo" && pp?.velo != null) {
        const z = zScore("p_velo", pp.velo);
        const lw = levelWord(z);
        label = `${ourPitcherLabel} 구속 ${pp.velo.toFixed(1)}mph${lw ? "(" + lw + ")" : ""} · 리그평균 ${meanOf("p_velo").toFixed(1)}mph`;
        if (z != null) goodForUsOverride = (z < 0) === (mode === "offense"); // 빠른 구속은 투수 쪽(수비)에 유리
      } else if (c.feature === "p_ext" && pp?.ext != null) {
        label = `${ourPitcherLabel} 익스텐션 ${pp.ext.toFixed(2)}ft · 리그평균 ${meanOf("p_ext").toFixed(2)}ft`;
      }
      if (!label) label = `${FEATURE_LABELS[c.feature]}`;
      const goodMdl = goodForUsOverride != null ? goodForUsOverride : (c.contrib >= 0) === (mode === "offense");
      const impact = c.contrib * wModel * downScale;
      // 모델은 비슷한 지표(타구속도·하드히트율 등)가 서로 겹쳐서, 한 지표의 모델상 기여 부호가 상식 방향과 반대로 나올 수 있음
      // 그런 경우엔 억지로 숫자를 보여주지 않고 '개별 영향 분리 불가'로 표시
      const ok = agrees(impact, goodMdl);
      items.push({ label, magnitude: ok ? Math.abs(impact) : 0, goodForUs: goodMdl, impact: ok ? impact : null, impactNote: ok ? null : "다른 지표와 겹쳐 개별 영향 분리 어려움" });
    }

    // 쌍 항목: 타구속도(투수 허용 + 타자), 하드히트율(투수 허용) — 모델 기여를 합산
    const pairItem = (kind) => {
      const { p, b } = pairBuf[kind];
      if (!p && !b) return;
      const contrib = (p?.contrib ?? 0) + (b?.contrib ?? 0);
      const impact = contrib * wModel * downScale;
      if (Math.abs(impact) < 0.0005) return;
      const parts = [];
      if (kind === "ev") {
        if (pp?.evallowed != null) { const z = zScore("p_evallowed", pp.evallowed); const lw = levelWord(z); parts.push(`${ourPitcherLabel} 허용 ${pp.evallowed.toFixed(1)}mph${lw ? "(" + lw + ")" : ""} · 리그평균 ${meanOf("p_evallowed").toFixed(1)}mph`); }
        if (bp?.ev != null) parts.push(`${ourBatterLabel} ${bp.ev.toFixed(1)}mph · 리그평균 ${meanOf("b_ev").toFixed(1)}mph`);
      } else {
        if (pp?.hardhitallowed != null) parts.push(`${ourPitcherLabel} 허용 ${(pp.hardhitallowed * 100).toFixed(0)}% · 리그평균 ${(meanOf("p_hardhitallowed") * 100).toFixed(0)}%`);
      }
      const title = kind === "ev" ? "타구속도" : "하드히트율";
      items.push({ label: parts.length ? `${title} — ${parts.join(" / ")}` : title, magnitude: Math.abs(impact), goodForUs: (impact >= 0) === (mode === "offense"), impact });
    };
    pairItem("ev"); pairItem("hh");
  }
  // 4. 상황별 보정 요인: 그 특성을 가진 쪽(타자/투수)이 우리 편인지 상대 편인지 명시하고, 실제로 그 선수에게 유리/불리한 특성인지 평이한 말로 설명
  const SITUATIONAL = [
    { key: "pinchHitApplied", owner: "batter", noun: "대타 적응력", good: "강한", bad: "약한", ownerGoodWhenNeg: false },
    { key: "pitchCountApplied", owner: "pitcher", noun: "투구수 영향", good: "적은", bad: "큰", ownerGoodWhenNeg: true },
  ];
  for (const f of SITUATIONAL) {
    const v = current[f.key];
    if (v == null || Math.abs(v) < 0.001) continue;
    const whose = f.owner === "batter" ? ourBatterLabel : ourPitcherLabel;
    const ownerGood = f.ownerGoodWhenNeg ? v < 0 : v >= 0;
    // pinchHit·pitchCount는 구장/상대전적 처리 뒤에 더해지므로 희석 없이 그대로, 나머지는 희석된 만큼만 최종값에 반영
    const impact = (f.key === "pinchHitApplied" || f.key === "pitchCountApplied") ? v : v * downScale;
    items.push({
      label: `${whose} ${ownerGood ? f.good : f.bad} ${f.noun}`,
      magnitude: Math.abs(impact), goodForUs: goodForUs(v), impact,
    });
  }
  // 암앵글 밴드(오버핸드/스리쿼터/사이드암/언더핸드) × 손 상성 (같은손/반대손 둘 다)
  if (current.armAnglePlatoonApplied != null && Math.abs(current.armAnglePlatoonApplied) >= 0.001 && pitcher) {
    const pp = PITCHER_PROFILE2[rawId(pitcher)];
    const ang = pp?.armangle;
    if (ang != null) {
      const bandLabel = ang >= 45 ? "오버핸드" : ang >= 30 ? "스리쿼터" : ang >= 0 ? "사이드암" : "언더핸드";
      const handLabel = current.armAngleIsOpposite ? "반대손" : "같은손";
      items.push({
        label: `${ourPitcherLabel} ${bandLabel} ${handLabel} 상성 (${ang.toFixed(0)}°)`,
        magnitude: Math.abs(current.armAnglePlatoonApplied * downScale), goodForUs: goodForUs(current.armAnglePlatoonApplied), impact: current.armAnglePlatoonApplied * downScale,
      });
    }
  }
  if (current.todayFormApplied != null && current.todayStats && Math.abs(current.todayFormApplied) >= 0.001) {
    const d = current.todayFormApplied;
    items.push({
      label: `${ourBatterLabel} 오늘 타격감 wOBA ${current.todayStats.woba.toFixed(3)}(${current.todayStats.n}타석)`,
      magnitude: Math.abs(d), goodForUs: goodForUs(d), impact: d,
    });
  }
  if (current.pitcherTodayFormApplied != null && current.pitcherTodayStats && Math.abs(current.pitcherTodayFormApplied) >= 0.001) {
    const d = current.pitcherTodayFormApplied;
    items.push({
      label: `${ourPitcherLabel} 오늘 투구 내용 wOBA ${current.pitcherTodayStats.woba.toFixed(3)}(${current.pitcherTodayStats.n}타석)`,
      magnitude: Math.abs(d), goodForUs: goodForUs(d), impact: d,
    });
  }
  // 3회전째: 투수 공통 효과(투수별 차이는 백테스트에서 노이즈)
  if (current.ttopApplied != null && Math.abs(current.ttopApplied) >= 0.001) {
    const v = current.ttopApplied * downScale;
    items.push({ label: `같은 타자를 3번째 이상 상대 — 투수 전반에 나타나는 3회전 효과`, magnitude: Math.abs(v), goodForUs: goodForUs(v), impact: v });
  }
  // 구장 효과
  if (current.park && Math.abs(current.park.impact ?? 0) >= 0.0005) {
    const v = current.park.impact * (current.bvp ? 1 - current.bvp.weight : 1);
    items.push({ label: `구장 효과${current.park.team ? " (" + current.park.team + ")" : ""} ${v >= 0 ? "타자 유리" : "투수 유리"}`, magnitude: Math.abs(v), goodForUs: goodForUs(v), impact: v });
  }
  // 주자 상황: 세트포지션 부담(stretch)과 주자 도루 위협(threat)
  if (current.runnerAdj) {
    const { stretch, threat } = current.runnerAdj;
    if (stretch && Math.abs(stretch * downScale) >= 0.0005) { const v = stretch * downScale; items.push({ label: current.runnerAdj.anyRunner ? "주자 출루 상황 (수비 위치·셋포지션 등 투수 공통 효과)" : "주자 없는 상황 (투수 공통 효과)", magnitude: Math.abs(v), goodForUs: goodForUs(v), impact: v }); }
    if (threat && Math.abs(threat * downScale) >= 0.0005) { const v = threat * downScale; items.push({ label: "주자 도루 위협(투수 신경 분산)", magnitude: Math.abs(v), goodForUs: goodForUs(v), impact: v }); }
  }
  // 수비 보정: 타자의 타구 방향 비율로 가중한 수비수 값(방향 자료가 없으면 7개 포지션 균등 평균). 음수 = 수비가 좋아서 타자 xwOBA를 깎음
  if (current.defenseApplied != null && Math.abs(current.defenseApplied) >= 0.0005) {
    const v = current.defenseApplied;
    const whose = mode === "offense" ? "상대 수비진" : "우리 수비진";
    const label = current.defenseWeighted
      ? `${whose}의 타자 타구 방향 가중 수비 ${v < 0 ? "우수" : "약함"} (타구가 많이 가는 방향의 수비수 기준)`
      : `${whose} 평균 수비 ${v < 0 ? "우수" : "약함"} (타구 방향 자료 없어 수비진 균등 평균)`;
    items.push({ label, magnitude: Math.abs(v * downScale), goodForUs: goodForUs(v), impact: v * downScale });
  }
  const sumImpact = items.reduce((a, i) => a + (i.impact ?? 0), 0);   // 목록에 안 보이는 항목까지 포함한 전체 합
  const shown = items.filter(i => i.impact == null || Math.round(Math.abs(i.impact) * 1000) > 1);   // 표시값이 ±0.001 이하인 항목은 목록에서 숨김 (합계에는 포함)
  const strengths = shown.filter(i => i.goodForUs).sort((a, b) => b.magnitude - a.magnitude);
  const weaknesses = shown.filter(i => !i.goodForUs).sort((a, b) => b.magnitude - a.magnitude);
  return { strengths, weaknesses, sumImpact };
}
// 강점/약점 한 줄: 라벨 + 그 요인이 최종 예상 xwOBA를 움직인 정도(추정치)
function FactorLi({ item, tone }) {
  const color = tone === "good" ? "var(--good)" : "var(--bad)";
  return (
    <li>
      {item.label}
      {item.impact != null && (
        <span className="mono" style={{ marginLeft: 6, color, fontWeight: 700, whiteSpace: "nowrap" }}>
          xwOBA {item.impact >= 0 ? "+" : ""}{item.impact.toFixed(3)}
        </span>
      )}
      {item.impact == null && item.impactNote && (
        <span style={{ marginLeft: 6, color: "var(--text-faint)", fontSize: 10.5 }}>({item.impactNote})</span>
      )}
    </li>
  );
}
// 현재 선수 대비 후보의 예상 xwOBA 증감. 타자는 높을수록, 투수(허용 xwOBA)는 낮을수록 유리
// 이번 이닝 첫 타석인지: 앱이 센 '이번 이닝 끝난 타석 수'(halfPA)가 있으면 그대로, 모를 때만 '아웃 0·주자 없음'으로 근사
// 후보 비교·추천에 쓰는 값: 새 이닝 시작(수비)이면 다음 세 타자 평균, 그 밖에는 지금 타석 예상 xwOBA
const selOf = (r) => (r && r.sel != null ? r.sel : r?.proj);
const isInningStart = (sit) => (sit.halfPA != null ? sit.halfPA === 0 : (sit.outs === 0 && !(sit.first || sit.second || sit.third)));
function xwobaDelta(mode, curProj, altProj) {
  if (curProj == null || altProj == null) return null;
  const d = altProj - curProj;
  const good = mode === "offense" ? d > 0 : d < 0;
  const tone = Math.abs(d) < 0.0005 ? "neutral" : good ? "good" : "bad";
  return { d, tone, text: (d >= 0 ? "+" : "") + d.toFixed(3), word: tone === "neutral" ? "동일" : good ? "유리" : "불리" };
}
const DELTA_COLOR = { good: "var(--good)", bad: "var(--bad)", neutral: "var(--text-dim)" };
function RecommendationCard({ mode, sit, current, best, worth, leagueAvg, currentBatter, currentPitcher, pcGuide, lv, minScore, minInning, marginThreshold, effectiveMinScore, todayBad, fadingTtop, newInningPull, heldCount, closerForce }) {
  if (!current) return (
    <div className="card" style={{ padding: 20, textAlign: "center", color: "var(--text-faint)", fontSize: 13 }}>
      {mode === "offense" ? "현재 타자 데이터가 없습니다" : "현재 투수 데이터가 없습니다"}
    </div>
  );
  const batter = mode === "offense" ? current : currentBatter;
  const pitcher = mode === "offense" ? currentPitcher : current;
  const pcHigh = pcGuide && (pcGuide.level === "많음" || pcGuide.level === "최다권");
  const pcLow = pcGuide && pcGuide.level === "적음";
  // 먼저 핵심 사유(reasonCore)의 '종류'부터 정함 — '아직 경기 초반' 계열은 이미 그 자체로
  // '~이지만'(역접) 문장을 품고 있어서, 앞에 투구수 등의 역접 문구를 또 붙이면 역접이 두 번 겹쳐 어색해짐
  let reasonKind, reasonCore;
  if (worth) {
    reasonKind = closerForce ? "closer" : "worth";
  } else if (heldCount) {
    reasonKind = "midAtBat";
  } else if (!best) {
    reasonKind = "noBest";
  } else if (selOf(current) != null && selOf(best) != null &&
    (mode === "offense" ? (selOf(best) - selOf(current)) <= (marginThreshold ?? 0.02) : (selOf(current) - selOf(best)) <= (marginThreshold ?? 0.02))) {
    reasonKind = "marginNotMet";
  } else if (minInning != null && sit.inning < minInning && lv && minScore != null && lv.score >= minScore) {
    reasonKind = "earlyInning";
  } else if (pcGuide?.role === "선발" && sit.inning < 5 && lv && minScore != null && effectiveMinScore != null &&
    lv.score >= minScore && lv.score < effectiveMinScore) {
    reasonKind = "earlyInning";
  } else {
    reasonKind = "lowImportance";
  }
  // 투구수뿐 아니라 '오늘 안 좋음 / 3회전 페이드 / 득점권에 약함' 중에서도 가장 두드러진 신호 하나를 골라 문장 앞에 붙임
  // (전부 나열하면 문장이 늘어지므로 우선순위대로 하나만 보여주되, 실제 판단 자체는 모든 신호를 같이 반영함)
  // earlyInning 사유는 이미 자체적으로 역접 구조를 쓰고 있어서 이 문구는 생략함
  let pcClause = "";
  if (reasonKind !== "earlyInning" && reasonKind !== "closer") {
    if (pcHigh) {
      pcClause = worth ? "투구수가 많고 " : "투구수가 많으나 ";
    } else if (newInningPull && worth) {
      pcClause = "새 이닝 시작 시점에 투구수가 쌓였고 ";
    } else if (todayBad) {
      pcClause = worth ? "오늘 투구 내용이 좋지 않고 " : "오늘 투구 내용이 좋지 않으나 ";
    } else if (fadingTtop) {
      pcClause = worth ? "타순 3회전째 페이드가 뚜렷하고 " : "타순 3회전째 페이드가 뚜렷하나 ";
    } else if (pcLow) {
      pcClause = worth ? "투구수는 적지만 " : "";
    }
  }
  // pcClause가 순접('~고', 같은 방향으로 보강)일 때만 '~도'가 맞고, 역접('~나'/'~지만')이거나 없으면 '~가'가 맞음
  const leverageParticle = pcClause.endsWith("고 ") ? "도" : "가";
  if (reasonKind === "closer") {
    reasonCore = `${sit.inning}회 세이브 상황이므로`;
  } else if (reasonKind === "worth") {
    // 실제 상황 중요도가 기준을 넘었을 때만 '중요도 높음'을 근거로 듦 — 다른 지표(투구수·오늘 내용 등)만으로 교체를 검토하는 경우엔 상단 중요도 표시와 모순되지 않도록 대안과의 차이를 근거로 함
    // 상단 '상황 중요도' 표시와 말이 어긋나지 않게: 실제 단계가 높음/매우 높음일 때만 '높은 편'이라고 말하고, 보통 이하이면 대안과의 차이를 근거로 듦
    const importanceHigh = lv && (lv.level === "높음" || lv.level === "매우 높음") && effectiveMinScore != null && lv.score >= effectiveMinScore;
    reasonCore = importanceHigh
      ? `상황 중요도${leverageParticle} 높은 편이므로`
      : `${mode === "offense" ? "대타 후보" : "교체 후보"}와의 ${mode === "offense" ? "예상 xwOBA" : "예상 허용 xwOBA"} 차이가 크므로`;
  } else if (reasonKind === "midAtBat") {
    reasonCore = "타자를 이미 상대 중이므로";
  } else if (reasonKind === "noBest") {
    reasonCore = mode === "offense" ? "기용할 만한 대타 후보가 없으므로" : "교체할 만한 불펜 투수가 없으므로";
  } else if (reasonKind === "marginNotMet") {
    // 더 나은 후보가 아예 없는 경우와, 있지만 차이가 작은 경우를 구분해서 말함
    const betterExists = selOf(current) != null && selOf(best) != null && (mode === "offense" ? selOf(best) > selOf(current) : selOf(best) < selOf(current));
    reasonCore = betterExists
      ? `교체 후보와의 ${mode === "offense" ? "예상 xwOBA" : "예상 허용 xwOBA"} 차이가 작으므로`
      : `${mode === "offense" ? "현재 타자보다" : "현재 투수보다"} 나은 교체 후보가 없으므로`;
  } else if (reasonKind === "earlyInning") {
    reasonCore = `상황 중요도는 ${lv.level}이지만 아직 경기 초반이므로`;
  } else {
    reasonCore = `상황 중요도${leverageParticle} 낮은 편이므로`;
  }
  const verdictText = worth && best
    ? `${pcClause}${reasonCore}, ${best.name}(${best.proj3 != null ? "다음 세 타자 평균 " : ""}${mode === "offense" ? "예상 xwOBA" : "예상 허용 xwOBA"} ${fmt(selOf(best))})로 ${mode === "offense" ? "대타 기용" : "투수 교체"} 추천`
    : `${pcClause}${reasonCore}, 현재 ${mode === "offense" ? "타자" : "투수"} 유지 권장`;
  return (
    <div className="card" style={{ padding: "14px 16px", borderLeft: "4px solid " + (worth ? "var(--accent)" : "#D9DEE3"), borderRadius: "8px 12px 12px 8px" }}>
      {current.splitOnly && <div style={{ fontSize: 11, color: "#B45309", fontWeight: 600, marginBottom: 6 }}>{mode === "offense" ? "상대 투수" : "상대 타자"} 데이터가 없어 상대 손 스플릿만으로 비교한 값입니다 (모델 미반영)</div>}
      <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
        <span className="pill" style={{ background: "#F1F3F5", color: "var(--text-dim)" }}>{sit.inning}회 {sit.outs}아웃</span>
        {worth ? <RefreshCw size={15} color="var(--accent)" /> : <Info size={15} color="var(--text-faint)" />}
        <span className="headline" style={{ fontSize: 15 }}>
          {worth ? `${mode === "offense" ? "대타" : "교체"} 검토: ${best?.name}` : `현재 ${mode === "offense" ? "타자" : "투수"} 유지 권장`}
        </span>
      </div>
      {current.proj != null && (() => {
        const { strengths, weaknesses } = buildFactorList(current, mode, batter, pitcher, leagueAvg);
        return (
          <>
            <div style={{ fontSize: 13, color: "var(--text-dim)", marginBottom: 10 }}>
              {mode === "offense" ? "현재 타자" : "현재 투수"} {current.name} {mode === "offense" ? "예상 xwOBA" : "예상 허용 xwOBA"}{" "}
              <span className="mono" style={{ color: "var(--text)", fontWeight: 600 }}>{fmt(current.proj)}</span>
            </div>
            {best && best.id !== current.id && (() => {
              const dl = xwobaDelta(mode, current.proj, best.proj);
              if (!dl) return null;
              return (
                <div style={{ fontSize: 13, color: "var(--text-dim)", margin: "-4px 0 10px" }}>
                  {mode === "offense" ? "대타 후보" : "교체 후보"} {best.name} {mode === "offense" ? "예상 xwOBA" : "예상 허용 xwOBA"}{" "}
                  <span className="mono" style={{ color: "var(--text)", fontWeight: 600 }}>{fmt(best.proj)}</span>{" "}
                  <span className="mono" style={{ color: DELTA_COLOR[dl.tone], fontWeight: 700 }}>({dl.text})</span>{" "}
                  <span style={{ color: DELTA_COLOR[dl.tone], fontSize: 11.5 }}>현재 대비 {dl.word}</span>
                </div>
              );
            })()}
            {best && best.id !== current.id && current.proj3 != null && best.proj3 != null && (() => {
              const d3 = xwobaDelta(mode, current.proj3, best.proj3);
              if (!d3) return null;
              return (
                <div style={{ fontSize: 12.5, color: "var(--text-dim)", margin: "-4px 0 10px" }}>
                  새 이닝은 다음 세 타자 평균으로 판단합니다. 현재 <span className="mono" style={{ color: "var(--text)", fontWeight: 600 }}>{fmt(current.proj3)}</span>
                  {" → "}후보 <span className="mono" style={{ color: "var(--text)", fontWeight: 600 }}>{fmt(best.proj3)}</span>{" "}
                  <span className="mono" style={{ color: DELTA_COLOR[d3.tone], fontWeight: 700 }}>({d3.text})</span>
                </div>
              );
            })()}
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <div>
                <div style={{ fontSize: 11, fontWeight: 600, color: "var(--good)", marginBottom: 4 }}>강점</div>
                {strengths.length === 0 ? (
                  <div style={{ fontSize: 11.5, color: "var(--text-faint)" }}>두드러진 강점 없음</div>
                ) : (
                  <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12, color: "var(--text-dim)", lineHeight: 1.6 }}>
                    {strengths.map((s, i) => <FactorLi key={i} item={s} tone="good" />)}
                  </ul>
                )}
              </div>
              <div>
                <div style={{ fontSize: 11, fontWeight: 600, color: "var(--bad)", marginBottom: 4 }}>약점</div>
                {weaknesses.length === 0 ? (
                  <div style={{ fontSize: 11.5, color: "var(--text-faint)" }}>두드러진 약점 없음</div>
                ) : (
                  <ul style={{ margin: 0, paddingLeft: 16, fontSize: 12, color: "var(--text-dim)", lineHeight: 1.6 }}>
                    {weaknesses.map((w, i) => <FactorLi key={i} item={w} tone="bad" />)}
                  </ul>
                )}
              </div>
            </div>
            <p style={{ fontSize: 12.5, color: "var(--text-dim)", lineHeight: 1.6, margin: "10px 0 0" }}>
              {verdictText}
            </p>
          </>
        );
      })()}
    </div>
  );
}
const MODE_BAR_H = 26;   // 화면 맨 위 공격/수비 색 띠 높이 (sticky 바들은 이 아래에 붙임)
// 다음 타석 미리보기: 다음 타순 타자 1명이 지금 투수를 상대할 때의 예상 xwOBA + 그 타자의 대타 후보(우리 공격이면 우리 벤치, 수비면 상대 벤치)
function NextBatterPreview({ pv }) {
  if (!pv) return null;
  const nm = pv.batter ? pv.batter.name : (pv.unknown?.name || "");
  const diffCur = pv.proj != null && pv.curProj != null ? xwobaDelta(pv.mode, pv.curProj, pv.proj) : null;
  const cell = { padding: "7px 12px" };
  return (
    <div className="card" style={{ padding: 0, overflow: "hidden" }}>
      <div style={{ padding: "10px 12px", borderBottom: "1px solid #ECEEF0", display: "flex", alignItems: "baseline", gap: 8, flexWrap: "wrap" }}>
        <b style={{ fontSize: 13 }}>다음 타석 미리보기</b>
        <span style={{ fontSize: 12.5 }}>{pv.slotNo}번 {pv.pos ? `(${pv.pos}) ` : ""}{nm}</span>
        {pv.batter && <span style={{ fontSize: 11, color: "var(--text-faint)" }}>{playerTag(pv.batter)}</span>}
      </div>
      {pv.proj == null ? (
        <div style={{ padding: "10px 12px", fontSize: 12, color: "var(--text-faint)" }}>{pv.batter ? "상대 투수 정보가 없어 예상값을 계산하지 못했습니다." : "이 타자는 앱 데이터에 없어 예상값을 계산하지 못합니다."}</div>
      ) : (
        <div style={{ padding: "10px 12px", fontSize: 12.5, display: "flex", gap: 8, alignItems: "baseline", flexWrap: "wrap" }}>
          <span style={{ color: "var(--text-dim)" }}>{pv.pitcher.name.split(",")[0]}{pv.mode === "offense" ? " 상대 예상 xwOBA" : " 예상 허용 xwOBA"}</span>
          <b className="mono" style={{ fontSize: 15 }}>{fmt(pv.proj)}</b>
          {diffCur && <span className="mono" style={{ fontWeight: 600, color: DELTA_COLOR[diffCur.tone] }}>현재 타자 대비 {diffCur.text}</span>}
        </div>
      )}
      {pv.pinch.length > 0 && (
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5, whiteSpace: "nowrap", borderTop: "1px solid #ECEEF0" }}>
          <thead><tr style={{ color: "var(--text-faint)", textAlign: "left" }}>
            <th style={{ ...cell, fontWeight: 500 }}>{pv.mode === "offense" ? "대타 후보" : "우리 투수 후보"}</th><th style={{ ...cell, fontWeight: 500 }}>{pv.mode === "offense" ? "포지션" : "보직"}</th><th style={{ ...cell, fontWeight: 500 }}>{pv.mode === "offense" ? "예상 xwOBA" : "예상 허용 xwOBA"}</th><th style={{ ...cell, fontWeight: 500 }}>{pv.mode === "offense" ? "다음 타자 대비" : "현재 투수 대비"}</th>
          </tr></thead>
          <tbody>
            {pv.pinch.map(c => {
              const dl = xwobaDelta(pv.mode, pv.proj, c.proj);   // 색은 우리 팀 기준 (수비 화면에서 대타가 더 높으면 빨강)
              return (
                <tr key={c.id} style={{ borderTop: "1px solid #F5F6F8" }}>
                  <td style={cell}>{c.name}</td>
                  <td style={{ ...cell, color: "var(--text-dim)" }}>{playerTag(c)}</td>
                  <td className="mono" style={{ ...cell, fontWeight: 600 }}>{fmt(c.proj)}</td>
                  <td className="mono" style={{ ...cell, fontWeight: 600, color: dl ? DELTA_COLOR[dl.tone] : "var(--text-faint)" }}>{dl ? dl.text : "-"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      )}
    </div>
  );
}
function CandidateTable({ mode, rows, best, currentId, setCurrentId, setConsec, onConfirmSub, consecUi, next3Names = null }) {
  const cols = mode === "offense"
    ? ["현재", "타자", "팀", "포지션", "표본", "종합", "현재 대비", "스플릿", "모델", "수비", ""]
    : ["현재", "투수", "팀", "보직", "표본", "종합", "현재 대비", ...(rows.some(r => r.proj3 != null) ? ["다음 3타자 평균"] : []), "스플릿", "모델", "연투 · 상태", ""];
  const curRow = rows.find(r => r.isCurrent);
  const has3 = mode === "defense" && rows.some(r => r.proj3 != null);
  return (
    <div className="card scrollhide" style={{ padding: 0, overflowX: "auto" }}>
      {mode === "defense" && consecUi && (
        <div style={{ display: "flex", alignItems: "center", gap: 8, padding: "8px 12px", borderBottom: "1px solid #ECEEF0", fontSize: 12 }}>
          <span style={{ color: "var(--text-dim)" }}>연투 일수</span>
          {[["auto", "경기일 기준 자동"], ["manual", "직접 입력"]].map(([k, l]) => (
            <button key={k} onClick={() => consecUi.onChange(k)} className="tab-btn"
              style={{ fontSize: 11.5, padding: "3px 9px", borderRadius: 6, cursor: "pointer", border: "1px solid " + ((consecUi.auto ? "auto" : "manual") === k ? "var(--accent-border)" : "#E3E6E9"), background: (consecUi.auto ? "auto" : "manual") === k ? "var(--accent-bg)" : "none", color: (consecUi.auto ? "auto" : "manual") === k ? "var(--accent)" : "var(--text-dim)" }}>{l}</button>
          ))}
          {consecUi.info && <span style={{ color: "var(--text-faint)", fontSize: 11 }}>{consecUi.info}</span>}
        </div>
      )}
      {has3 && next3Names && (
        <div style={{ padding: "8px 12px", borderBottom: "1px solid #ECEEF0", fontSize: 11.5, color: "var(--text-dim)" }}>
          새 이닝 시작: 다음 세 타자({next3Names.join(" · ")}) 평균 예상 허용 xwOBA로 후보 순서와 교체 추천을 판단합니다. 이닝 중간 교체는 지금 타자 한 명 기준입니다.
        </div>
      )}
      <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5, whiteSpace: "nowrap" }}>
        <thead>
          <tr style={{ color: "var(--text-faint)", textAlign: "left" }}>
            {cols.map((h, i) => <th key={h + i} style={{ padding: "10px 12px", fontWeight: 500, borderBottom: "1px solid #ECEEF0" }}>{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map(r => (
            <tr key={r.id} style={{ borderBottom: "1px solid #F5F6F8", opacity: (mode === "offense" && !r.isCurrent && !r.eligible) ? 0.5 : 1 }}>
              <td style={{ padding: "9px 12px" }}><input type="radio" checked={r.isCurrent} onChange={() => setCurrentId(r.id)} disabled={mode === "offense"} /></td>
              <td style={{ padding: "9px 12px" }}>{r.name}</td>
              <td style={{ padding: "9px 12px", color: "var(--text-dim)" }}>{r.team}</td>
              <td style={{ padding: "9px 12px", color: "var(--text-dim)" }}>{playerTag(r)}</td>
              <td className="mono" style={{ padding: "9px 12px", color: "var(--text-dim)" }}>{r.pa}</td>
              <td className="mono" style={{ padding: "9px 12px", fontWeight: 600, color: r.id === best?.id ? "var(--accent)" : "var(--text)" }}>{fmt(r.proj)}</td>
              {(() => {
                const dl = r.isCurrent ? null : xwobaDelta(mode, curRow?.proj, r.proj);
                return <td className="mono" style={{ padding: "9px 12px", fontWeight: 600, color: dl ? DELTA_COLOR[dl.tone] : "var(--text-faint)" }}>{dl ? dl.text : "-"}</td>;
              })()}
              {has3 && (() => {
                const d3 = r.isCurrent ? null : xwobaDelta(mode, curRow?.proj3, r.proj3);
                return <td className="mono" style={{ padding: "9px 12px", color: "var(--text-dim)" }}>{fmt(r.proj3)}{d3 && <span style={{ marginLeft: 6, fontWeight: 600, color: DELTA_COLOR[d3.tone] }}>{d3.text}</span>}</td>;
              })()}
              <td className="mono" style={{ padding: "9px 12px", color: "var(--text-dim)" }}>{fmt(r.split?.value)}</td>
              <td className="mono" style={{ padding: "9px 12px", color: "var(--text-dim)" }}>{fmt(r.model?.value)}</td>
              {mode === "offense" && (
                <td style={{ padding: "9px 12px" }}>
                  {r.isCurrent ? null : r.eligible ? <Badge tone="good">적합</Badge> : <Badge tone="bad">공백우려</Badge>}
                </td>
              )}
              {mode === "defense" && (
                <td style={{ padding: "9px 12px", whiteSpace: "nowrap" }}>
                  {!r.isStarterRow && (
                    <span title="어제까지 며칠 연속 등판했는지 (0 = 연투 아님)" style={{ display: "inline-flex", alignItems: "center", gap: 1, marginRight: 6 }}>
                      {setConsec && <button onClick={() => setConsec(r.id, r.consec - 1)} className="tab-btn" style={{ background: "none", border: "none", cursor: "pointer", color: "var(--text-faint)", padding: "0 3px" }}>−</button>}
                      <span className="mono" style={{ minWidth: 12, textAlign: "center", fontWeight: 600, fontSize: 12 }}>{r.consec}</span>
                      {setConsec && <button onClick={() => setConsec(r.id, r.consec + 1)} className="tab-btn" style={{ background: "none", border: "none", cursor: "pointer", color: "var(--text-faint)", padding: "0 3px" }}>+</button>}
                    </span>
                  )}
                  {r.avail?.level === "rest" ? <span title={availTitle(r.avail)}><Badge tone="bad">{r.avail.label}</Badge></span>
                    : r.avail?.level === "caution" ? <span title={availTitle(r.avail)}><Badge tone="neutral">주의</Badge></span>
                    : <span title={availTitle(r.avail)} style={{ color: "var(--text-faint)", fontSize: 11 }}>{r.avail && !r.isStarterRow ? "가용" : ""}</span>}
                </td>
              )}
              <td style={{ padding: "9px 12px" }}>
                {!r.isCurrent && r.eligible && onConfirmSub && (
                  <button onClick={() => onConfirmSub(r)} className="tab-btn"
                    style={{ fontSize: 10.5, padding: "4px 8px", borderRadius: 6, border: "1px solid var(--accent-border)", background: "var(--accent-bg)", color: "var(--accent)", cursor: "pointer", whiteSpace: "nowrap" }}>
                    교체 확정
                  </button>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ============================= MLB 경기 불러오기 (선발 예고·라인업·주심) ============================= */
const BATTERS_BY_ID = Object.fromEntries(BATTERS.map(p => [p.id, p]));
const PITCHERS_BY_ID = Object.fromEntries(PITCHERS.map(p => [p.id, p]));
const localTodayIso = () => { const d = new Date(); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`; };
// 한 타석의 투구 목록: 구종 · 구속 · 판정 (마지막 공은 굵게)
function PitchSeq({ pitches }) {
  if (!pitches || !pitches.length) return null;
  return (
    <div style={{ fontSize: 12, color: "var(--text-dim)", marginTop: 2, lineHeight: 1.6 }}>
      {pitches.map((p, i) => (
        <span key={i} style={{ fontWeight: i === pitches.length - 1 ? 700 : 400, whiteSpace: "nowrap" }}>
          {i > 0 && <span style={{ color: "var(--text-faint)" }}>{"  ›  "}</span>}
          {PITCH_NAMES_KR[p.t] || p.t || "구종 미상"}{p.mph != null ? ` ${Math.round(p.mph)}` : ""} {koreanCall(p.call) || "-"}{p.b != null && p.s != null ? ` (${p.b}-${p.s})` : ""}
        </span>
      ))}
    </div>
  );
}
// 실시간 동기화·리플레이 패널: 불러온 경기의 이닝·아웃·주자·점수·카운트·타자·투수·투구수·교체를 앱에 자동 반영
function LiveSync({ ctx, onLive, setLiveOn, onReplayState, onToggleReview }) {
  const [mode, setMode] = useState("off");          // off | live | replay
  const [info, setInfo] = useState("");
  const [err, setErr] = useState("");
  const [stamps, setStamps] = useState([]);
  const [pos, setPos] = useState(0);
  const [vk, setVk] = useState(null);   // 같은 기록 시점 안에서 공 하나씩 되짚을 때, 그 타석에서 보여줄 이벤트 수 (null = 전부)
  const vkRef = useRef(null); vkRef.current = vk;
  const [playing, setPlaying] = useState(false);
  const [playMs, setPlayMs] = useState(2500);   // 자동 재생 간격(ms)
  const [snap, setSnap] = useState(null);         // 화면에 크게 보여줄 현재 상황
  const [lastPlay, setLastPlay] = useState(null);   // 가장 최근 완료된 타석 결과
  const [detail, setDetail] = useState(true);   // 점수판·타석 결과·투구 목록 펼침 여부
  const [subs, setSubs] = useState([]);   // 현재 타석에서 일어난 교체 이벤트
  const [curPitches, setCurPitches] = useState([]);   // 진행 중인 타석의 지금까지 투구
  const busyRef = useRef(false);
  const ctxRef = useRef(ctx); ctxRef.current = ctx;
  const onLiveRef = useRef(onLive); onLiveRef.current = onLive;   // 타이머 안에서도 항상 최신 상태를 보고 적용
  const onReplayStateRef = useRef(onReplayState); onReplayStateRef.current = onReplayState;
  const visitedRef = useRef(new Set());   // 리플레이에서 실제로 지나간 시점 (건너뛴 시점은 앱 검토를 계산하지 못했으므로 비교에서 빠짐)
  useEffect(() => {
    if (mode !== "replay") { visitedRef.current = new Set(); onReplayStateRef.current?.({ replay: false, atEnd: false, visited: 0, total: 0 }); return; }
    if (!stamps.length) return;
    visitedRef.current.add(pos);
    onReplayStateRef.current?.({ replay: true, atEnd: pos >= stamps.length - 1, visited: visitedRef.current.size, total: stamps.length });
  }, [mode, pos, stamps.length]);
  const cacheRef = useRef(new Map());   // 리플레이: 시점별 피드 캐시 (한 칸 단위 탐색과 화면 반영이 같은 응답을 재사용)
  const getLive = async (timecode) => {
    if (timecode == null) return fetchLive(ctxRef.current.pk, null);
    const c = cacheRef.current;
    if (c.has(timecode)) return c.get(timecode);
    const l = await fetchLive(ctxRef.current.pk, timecode);
    if (l) { if (c.size > 60) c.delete(c.keys().next().value); c.set(timecode, l); }
    return l;
  };
  const sync = async (timecode = null) => {
    if (busyRef.current) return null;
    busyRef.current = true;
    try {
      let live = await getLive(timecode);
      if (live && timecode != null && vkRef.current != null && live.cur) live = { ...live, ...countAfter(live.cur, vkRef.current) };
      // 타석이 끝난 상태(볼넷·안타 등)면 앱 상태는 다음 타자 0-0 으로 (끝난 타자가 대타 검토 등에 다시 뜨지 않도록)
      if (live && live.ended && live.nextBatter && (timecode == null || vkRef.current == null || (live.cur && vkRef.current >= live.cur.evs.length))) live = { ...live, batterId: live.nextBatter.id, batterName: live.nextBatter.name, balls: 0, strikes: 0 };
      if (!live) throw new Error("라이브 데이터가 비어 있습니다");
      onLiveRef.current(advanceIfHalfOver(live));   // 3아웃이면 앱 상태는 바로 다음 반이닝(공수 교대)으로
      setErr("");
      { const hide = timecode != null && vkRef.current != null && live.cur ? live.cur.ab : null; const lp = [...(live.plays || [])].reverse().find(x => x.desc && x.idx !== hide); setLastPlay(lp ? { desc: lp.desc, ko: koreanPlay(lp), inning: lp.inning, top: lp.top, pitches: lp.pitches || [] } : null);
        const shown = live.cur && (hide != null || !(live.plays || []).some(x => x.idx === live.cur.ab));
        const evs = shown ? (vkRef.current != null && timecode != null ? live.cur.evs.slice(0, vkRef.current) : live.cur.evs) : [];
        setCurPitches(evs.map(e => e?.pitch).filter(Boolean));
        // 교체는 그 교체가 일어난 타석이 끝날 때까지 보여주고, 다음 타석부터 숨김
        const subList = shown ? evs.map(e => e?.sub).filter(Boolean) : ((live.plays || []).find(x => live.cur && x.idx === live.cur.ab)?.subs || []);
        setSubs(live.cur ? subList.map(sb => ({ inning: live.cur.inning, top: live.cur.top, ko: koreanSub(sb) })) : []); }
      setSnap({ inning: live.inning, top: live.top, outs: live.outs, balls: live.balls, strikes: live.strikes, away: live.awayRuns, home: live.homeRuns, line: live.line, batter: live.batterName, pitcher: live.pitcherName, final: live.state === "Final" });
      setInfo(`${live.inning}회 ${live.top ? "초" : "말"} · ${live.outs}아웃 · ${live.awayRuns}:${live.homeRuns} · 카운트 ${live.balls}-${live.strikes} · 타자 ${live.batterName || "-"} · 투수 ${live.pitcherName || "-"}${live.state === "Final" ? " · 경기 종료" : ""}`);
      return live;
    } catch (e) { setErr(`동기화 실패 (${e.message || e})`); return null; }
    finally { busyRef.current = false; }
  };
  // 실시간: 15초마다 최신 상태로 맞춤 (경기가 끝나면 멈춤)
  useEffect(() => {
    if (mode !== "live") return undefined;
    let stop = false;
    const tick = async () => { const l = await sync(); if (l && l.state === "Final") { stop = true; setMode("off"); } };
    tick();
    const id = setInterval(() => { if (!stop) tick(); }, 15000);
    return () => { stop = true; clearInterval(id); };
  }, [mode, ctx?.pk]);
  // 리플레이: 지난 경기의 기록 시점을 하나씩 되짚기
  // 빠르게 넘겨도 마지막으로 고른 시점만 순서대로 반영되도록 대기열(wantRef)로 처리
  const wantRef = useRef(null); const drainingRef = useRef(false);
  useEffect(() => {
    if (mode !== "replay" || !stamps.length) return;
    wantRef.current = stamps[Math.min(pos, stamps.length - 1)];
    (async () => {
      if (drainingRef.current) return;
      drainingRef.current = true;
      while (wantRef.current != null) { const tc = wantRef.current; wantRef.current = null; busyRef.current = false; await sync(tc); }
      drainingRef.current = false;
    })();
  }, [mode, pos, vk, stamps]);
  useEffect(() => {
    if (!playing || mode !== "replay") return undefined;
    const id = setInterval(() => { if (posRef.current >= stamps.length - 1) { setPlaying(false); return; } stepRefFn.current(1); }, playMs);
    return () => clearInterval(id);
  }, [playing, mode, stamps.length, playMs]);
  // 키보드 ←/→ 로 이전/다음 (입력창·선택창에 포커스가 있을 땐 무시)
  useEffect(() => {
    if (mode !== "replay" || !stamps.length) return undefined;
    const onKey = (e) => {
      const t = e.target, tag = t && t.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (t && t.isContentEditable)) return;
      if (e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.key === "ArrowLeft") { e.preventDefault(); setPlaying(false); stepRefFn.current(-1); }
      else if (e.key === "ArrowRight") { e.preventDefault(); setPlaying(false); stepRefFn.current(1); }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [mode, stamps.length]);
  // 공 하나·이벤트 하나 단위 이동: 기록 시점을 한 칸씩 훑어 공/이벤트 수(sig)가 바뀌는 첫 시점으로 이동
  const stepRef = useRef(false); const posRef = useRef(0); posRef.current = pos;
  const scanFrom = async (from, dir) => {   // from 시점의 공/이벤트 수(sig)가 달라지는 첫 시점을 찾음 (없으면 한 시점만 이동)
    const base = (await getLive(stamps[from]))?.sig;
    let j = from;
    for (let t = 0; t < 60; t++) {
      const nx = j + dir; if (nx < 0 || nx >= stamps.length) return j === from ? from : j;
      j = nx;
      const l = await getLive(stamps[j]);
      if (l && l.sig !== base) {
        if (dir > 0) {   // 같은 단계의 마지막 시점까지 이어서 이동: 마지막 공과 타석 결과(종료 표시)가 한 번에 나오도록
          for (let u = 0; u < 60 && j + 1 < stamps.length; u++) { const l2 = await getLive(stamps[j + 1]); if (l2 && l2.sig === l.sig) j++; else break; }
        }
        return j;
      }
    }
    return Math.max(0, Math.min(stamps.length - 1, from + dir));
  };
  const kminOf = (B, L) => (B?.cur && L?.cur && B.cur.ab === L.cur.ab ? B.cur.evs.length + 1 : 0);   // B→L 사이에서 한 공씩 보여줄 때 첫 번째 중간 상태의 이벤트 수
  const stepOnce = async (dir, pos0, vk0) => {
    const L0 = await getLive(stamps[pos0]); const len0 = L0?.cur?.evs.length ?? 0;
    if (dir > 0) {
      if (vk0 != null && vk0 < len0) return { pos: pos0, vk: vk0 + 1 >= len0 ? null : vk0 + 1 };
      if (pos0 >= stamps.length - 1) return { pos: pos0, vk: vk0 };
      const j = await scanFrom(pos0, 1); const L = await getLive(stamps[j]);
      const kmin = kminOf(L0, L);
      return { pos: j, vk: kmin < (L?.cur?.evs.length ?? 0) ? kmin : null };
    }
    // 뒤로
    const pb = pos0 > 0 ? await scanFrom(pos0, -1) : 0; const B = await getLive(stamps[pb]);
    const kmin = kminOf(B, L0);
    const cur = vk0 ?? len0;
    if (pos0 > 0 && cur - 1 >= kmin && cur - 1 < len0 && kmin < len0) return { pos: pos0, vk: cur - 1 };
    return pb === pos0 ? { pos: pos0, vk: vk0 } : { pos: pb, vk: null };
  };
  const stepEvent = async (dir, n = 1) => {
    if (stepRef.current || !stamps.length) return;
    stepRef.current = true;
    try {
      let p = posRef.current, v = vkRef.current;
      for (let k = 0; k < n; k++) { const r = await stepOnce(dir, p, v); if (r.pos === p && r.vk === v) break; p = r.pos; v = r.vk; }
      vkRef.current = v; setVk(v); setPos(p);
    } catch (e) { setErr(`이동하지 못했습니다 (${e.message || e})`); }
    finally { stepRef.current = false; }
  };
  const stepRefFn = useRef(stepEvent); stepRefFn.current = stepEvent;
  useEffect(() => { setLiveOn(mode !== "off"); return () => setLiveOn(false); }, [mode]);
  const startReplay = async () => {
    setErr(""); setInfo("기록 시점을 불러오는 중…");
    try {
      const ts = await fetchTimestamps(ctx.pk); cacheRef.current.clear();
      if (!ts.length) throw new Error("이 경기의 기록 시점이 없습니다");
      setStamps(ts); setPos(0); setVk(null); setMode("replay");
    } catch (e) { setErr(`리플레이를 시작하지 못했습니다 (${e.message || e})`); setInfo(""); }
  };
  const btn = { padding: "4px 9px", borderRadius: 6, fontSize: 11.5, border: "1px solid var(--accent-border)", background: "var(--accent-bg)", color: "var(--accent)", cursor: "pointer" };
  const plain = { ...btn, background: "#FFFFFF", color: "var(--text-dim)", border: "1px solid #D1D6DB" };
  return (
    <div className="card" style={{ position: "sticky", top: MODE_BAR_H, zIndex: 1000, padding: "8px 14px", boxShadow: "0 2px 8px rgba(0,0,0,0.12)", borderColor: "var(--accent-border)" }}>
      <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
        {mode !== "live" ? <button onClick={() => { setPlaying(false); setMode("live"); }} className="tab-btn" style={btn}>실시간 동기화 시작 (15초마다)</button>
          : <button onClick={() => setMode("off")} className="tab-btn" style={plain}>동기화 중지</button>}
        {mode !== "replay" ? <button onClick={startReplay} className="tab-btn" style={plain} title="이미 끝난 경기를 처음부터 한 구씩 되돌려 보며 앱이 어떻게 반응하는지 테스트">리플레이(지난 경기 테스트)</button>
          : <button onClick={() => { setPlaying(false); setMode("off"); }} className="tab-btn" style={plain}>리플레이 종료</button>}
        {mode === "live" && <button onClick={() => sync()} className="tab-btn" style={plain}>지금 동기화</button>}
        <span style={{ marginLeft: "auto", fontSize: 11, color: "var(--text-faint)" }}>{ctx.away} @ {ctx.home} (우리 팀 {ctx.mine})</span>
        <button onClick={() => setDetail(v => !v)} className="tab-btn" style={plain} title="점수판·타석 결과·투구 목록 접기/펴기">{detail ? "상세 접기 ▲" : "상세 보기 ▼"}</button>
      </div>
      {mode === "replay" && stamps.length > 0 && (
        <div style={{ display: "flex", gap: 6, alignItems: "center", marginTop: 8, flexWrap: "wrap" }}>
          <button onClick={() => stepEvent(-1)} className="tab-btn" style={plain} title="키보드 ← 로도 가능">◀ 이전 (←)</button>
          <button onClick={() => stepEvent(1)} className="tab-btn" style={plain} title="키보드 → 로도 가능">다음 (→) ▶</button>
          <button onClick={() => stepEvent(1, 10)} className="tab-btn" style={plain}>+10 ▶▶</button>
          <button onClick={() => setPlaying(v => !v)} className="tab-btn" style={btn}>{playing ? "일시정지" : "자동 재생"}</button>
          {[[1000, "1초"], [2500, "2.5초"], [5000, "5초"]].map(([ms, l]) => (
            <button key={ms} onClick={() => setPlayMs(ms)} className="tab-btn" title="자동 재생 간격"
              style={{ ...plain, padding: "4px 7px", ...(playMs === ms ? { background: "var(--accent-bg)", color: "var(--accent)", border: "1px solid var(--accent-border)", fontWeight: 700 } : {}) }}>{l}</button>
          ))}
          <button onClick={() => onToggleReview?.()} className="tab-btn" style={plain} title="앱이 교체 검토를 띄운 시점과 실제 감독의 교체를 한 화면에서 비교">교체 비교</button>
          <input type="range" min={0} max={stamps.length - 1} value={pos} onChange={e => { setPlaying(false); setVk(null); setPos(Number(e.target.value)); }} style={{ flex: 1, minWidth: 120 }} />
          <span className="mono" style={{ fontSize: 11, color: "var(--text-faint)" }}>{pos + 1}/{stamps.length}</span>
        </div>
      )}
      {snap && mode !== "off" ? (
        <div style={{ fontSize: 13.5, color: "var(--text-dim)", marginTop: 6 }}>
          <b>{snap.inning}회 {snap.top ? "초" : "말"}</b>
          {" · "}<b>{snap.outs}아웃</b>
          {" · "}<b>{snap.away}:{snap.home}</b>
          {" · 카운트 "}<b>{snap.balls}-{snap.strikes}</b>
          {" · 타자 "}{snap.batter || "-"}{" · 투수 "}{snap.pitcher || "-"}{snap.final ? " · 경기 종료" : ""}
        </div>
      ) : (info && <div style={{ fontSize: 13.5, color: "var(--text-dim)", marginTop: 6 }}>{info}</div>)}
      {snap?.line && mode !== "off" && detail && (() => {
        const L = snap.line, cols = Math.max(9, L.innings.length);
        const th = { padding: "1px 6px", fontWeight: 500, color: "var(--text-faint)", textAlign: "center" };
        const td = { padding: "1px 6px", textAlign: "center", minWidth: 18 };
        const row = (name, side) => (
          <tr>
            <td style={{ ...td, textAlign: "left", fontWeight: 700, color: "var(--text)", paddingLeft: 2 }}>{name}</td>
            {Array.from({ length: cols }, (_, i) => { const v = L.innings[i]?.[side]; return <td key={i} style={{ ...td, color: v == null ? "var(--text-faint)" : "var(--text)", background: i + 1 === snap.inning && (side === "away") === snap.top ? "var(--accent-bg)" : undefined, fontWeight: i + 1 === snap.inning && (side === "away") === snap.top ? 700 : 400 }}>{v == null ? (i + 1 > snap.inning || (i + 1 === snap.inning && (side === "away") !== snap.top) ? "" : "-") : v}</td>; })}
            <td style={{ ...td, fontWeight: 800, color: "var(--accent)" }}>{L[side].r}</td>
            <td style={td}>{L[side].h}</td><td style={td}>{L[side].e}</td><td style={td}>{L[side].bb ?? "-"}</td>
          </tr>
        );
        return (
          <div style={{ overflowX: "auto", marginTop: 6 }}>
            <table style={{ borderCollapse: "collapse", fontSize: 12.5, width: "100%" }} className="mono">
              <thead><tr><th style={{ ...th, textAlign: "left" }}>팀명</th>{Array.from({ length: cols }, (_, i) => <th key={i} style={th}>{i + 1}</th>)}<th style={{ ...th, color: "var(--accent)", fontWeight: 700 }}>R</th><th style={th}>H</th><th style={th}>E</th><th style={th} title="볼넷">B</th></tr></thead>
              <tbody>{row(ctx.away, "away")}{row(ctx.home, "home")}</tbody>
            </table>
          </div>
        );
      })()}
      {lastPlay && mode !== "off" && detail && curPitches.length === 0 && (
        <div style={{ fontSize: 13.5, color: "var(--text)", marginTop: 6, padding: "3px 8px", background: "#F8F9FA", borderRadius: 6, lineHeight: 1.45 }}>
          <b>최근 타석 결과</b> {lastPlay.inning != null && <span style={{ color: "var(--text-faint)" }}>({lastPlay.inning}회 {lastPlay.top ? "초" : "말"})</span>} {lastPlay.ko || lastPlay.desc}
          {lastPlay.ko && lastPlay.ko !== lastPlay.desc && <div style={{ fontSize: 11, color: "var(--text-faint)", marginTop: 1 }}>{lastPlay.desc}</div>}
          <PitchSeq pitches={lastPlay.pitches} />
        </div>
      )}
      {curPitches.length > 0 && mode !== "off" && detail && (
        <div style={{ fontSize: 13, marginTop: 6, padding: "3px 8px", background: "#F8F9FA", borderRadius: 6, lineHeight: 1.45 }}>
          <b>현재 타석 투구</b> <span style={{ color: "var(--text-faint)" }}>({curPitches.length}구)</span>
          <PitchSeq pitches={curPitches} />
        </div>
      )}
      {subs.length > 0 && mode !== "off" && detail && (
        <div style={{ fontSize: 13, marginTop: 6, padding: "3px 8px", background: "#F8F9FA", borderRadius: 6, lineHeight: 1.45 }}>
          <b>교체</b>
          {subs.map((x, i) => (
            <div key={i} style={{ fontSize: 12, color: "var(--text-dim)", fontWeight: i === subs.length - 1 ? 700 : 400 }}>
              {x.inning != null && <span style={{ color: "var(--text-faint)" }}>{x.inning}회 {x.top ? "초" : "말"} · </span>}{x.ko}
            </div>
          ))}
        </div>
      )}
      {err && <div style={{ fontSize: 11.5, color: "var(--bad)", marginTop: 6 }}>{err}</div>}
    </div>
  );
}

// 불러오기: 선택한 날짜의 경기 목록 → 경기·우리 팀(원정/홈) 선택 → 라인업·선발·주심을 앱에 채움
function GameLoader({ onApply, liveCtx, onLive, setLiveOn, onReplayState, onToggleReview }) {
  const [open, setOpen] = useState(false);
  const [date, setDate] = useState(localTodayIso());
  const [games, setGames] = useState(null);
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [notes, setNotes] = useState([]);
  const load = async () => {
    setBusy(true); setErr(""); setNotes([]);
    try { setGames(await fetchSchedule(date)); }
    catch (e) { setGames(null); setErr(`경기 목록을 불러오지 못했습니다 (${e.message || e}). 인터넷 연결을 확인하거나 잠시 뒤 다시 시도하세요.`); }
    setBusy(false);
  };
  const pick = async (g, mySide) => {
    setBusy(true); setErr(""); setNotes([]);
    try {
      const data = { away: { lineup: g.away.lineup, starter: g.away.probable }, home: { lineup: g.home.lineup, starter: g.home.probable } };
      if (g.state !== "Preview") {   // 이미 시작·종료된 경기는 박스스코어에서 실제 선발 라인업·선발 투수를 가져옴
        try {
          const b = await fetchBoxscore(g.pk);
          for (const k of ["away", "home"]) { if (b[k]?.lineup) data[k].lineup = b[k].lineup; if (b[k]?.starter) data[k].starter = b[k].starter; }
        } catch (e) { /* 박스스코어 실패 시 일정의 라인업·예고 선발을 그대로 사용 */ }
      }
      // 그날 1군 로스터로 벤치·불펜 구성 (실패하면 자동 구성으로 대체)
      const rosters = await Promise.all(["away", "home"].map(k => fetchRoster(g[k].teamId, date).catch(() => null)));
      data.away.roster = rosters[0]; data.home.roster = rosters[1];
      // 라인업이 아직 없는 팀은 직전 경기 라인업을 가져옴(실패하면 추천 라인업으로 대체됨)
      await Promise.all(["away", "home"].filter(k => !data[k].lineup).map(async k => {
        try { data[k].prev = await fetchPreviousLineup(g[k].teamId, g.date || date); } catch (e) { /* 직전 경기 조회 실패 → 추천 라인업 */ }
      }));
      setNotes(onApply(g, mySide, data));
    } catch (e) { setErr(`경기 정보를 적용하지 못했습니다 (${e.message || e}).`); }
    setBusy(false);
  };
  const stateText = (g) => g.state === "Final" ? "종료" : g.state === "Live" ? "진행 중" : g.detail === "Postponed" ? "연기" : "예정";
  const btn = { padding: "4px 9px", borderRadius: 6, fontSize: 11.5, border: "1px solid var(--accent-border)", background: "var(--accent-bg)", color: "var(--accent)", cursor: "pointer" };
  return (
    <>
    <div className="card" style={{ padding: 16 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
        <span className="headline" style={{ fontSize: 13, color: "var(--text-dim)" }}>MLB 경기 불러오기</span>
        <button onClick={() => setOpen(o => !o)} className="tab-btn" style={{ ...btn, background: "#FFFFFF", color: "var(--text-dim)", border: "1px solid #D1D6DB" }}>{open ? "접기" : "열기"}</button>
      </div>
      {open && (
        <div style={{ marginTop: 10 }}>
          <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
            <input type="date" value={date} onChange={e => e.target.value && setDate(e.target.value)} style={{ fontSize: 12.5 }} />
            <button onClick={load} disabled={busy} className="tab-btn" style={btn}>{busy ? "불러오는 중…" : "경기 목록"}</button>
          </div>
          {err && <div style={{ fontSize: 12, color: "var(--bad)", marginTop: 8 }}>{err}</div>}
          {games && games.length === 0 && <div style={{ fontSize: 12, color: "var(--text-faint)", marginTop: 8 }}>이 날짜에는 경기가 없습니다.</div>}
          {games && games.length > 0 && (
            <div style={{ marginTop: 8, maxHeight: 260, overflowY: "auto" }} className="scrollhide">
              {games.map(g => (
                <div key={g.pk} style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, padding: "7px 0", borderBottom: "1px solid #F5F6F8", fontSize: 12 }}>
                  <span>
                    <b>{g.away.team}</b> @ <b>{g.home.team}</b> <span style={{ color: "var(--text-faint)" }}>· {stateText(g)}</span>
                    <span style={{ display: "block", color: "var(--text-faint)", fontSize: 11 }}>
                      선발 {g.away.probable?.name || "미정"} vs {g.home.probable?.name || "미정"} · 라인업 {g.away.lineup && g.home.lineup ? "발표" : g.away.lineup || g.home.lineup ? "일부 발표" : g.state === "Preview" ? "미발표" : "경기 시작 후 확인"}
                    </span>
                  </span>
                  <span style={{ display: "flex", gap: 4, flex: "none" }}>
                    <button onClick={() => pick(g, "away")} disabled={busy} className="tab-btn" style={btn} title="원정팀을 우리 팀으로">우리 = {g.away.team}</button>
                    <button onClick={() => pick(g, "home")} disabled={busy} className="tab-btn" style={btn} title="홈팀을 우리 팀으로">우리 = {g.home.team}</button>
                  </span>
                </div>
              ))}
            </div>
          )}
          {notes.length > 0 && (
            <div style={{ marginTop: 8, fontSize: 11.5, color: "var(--text-dim)", lineHeight: 1.6 }}>
              {notes.map((n, i) => <div key={i} style={{ color: n.startsWith("⚠") ? "var(--bad)" : "var(--text-dim)" }}>{n}</div>)}
            </div>
          )}
        </div>
      )}
    </div>
    {liveCtx ? <LiveSync ctx={liveCtx} onLive={onLive} setLiveOn={setLiveOn} onReplayState={onReplayState} onToggleReview={onToggleReview} /> : (
      <div className="card" style={{ position: "sticky", top: MODE_BAR_H, zIndex: 1000, padding: "8px 14px", fontSize: 11.5, color: "var(--text-faint)", boxShadow: "0 2px 8px rgba(0,0,0,0.12)" }}>
        실시간 연동 — 위 'MLB 경기 불러오기'에서 경기와 우리 팀을 고르면 여기에 연동 바가 나타나고, 스크롤해도 화면 위에 고정됩니다.
      </div>
    )}
    </>
  );
}


// ---- 리플레이 종료 비교: 앱이 교체 검토를 띄운 시점 vs 실제 감독의 교체 (우리 팀 기준)
const halfKr = (inning, half) => `${inning}회${half === "top" ? "초" : "말"}`;
const KEPT_TEXT = { pitch: "감독은 이 투수를 그대로 둠", pinch: "감독은 이 타자를 그대로 타석에 세움", run: "감독은 이 주자를 그대로 둠", field: "감독은 이 수비수를 그대로 둠" };
const MISSED_TEXT = { pitch: "앱은 이 투수에 대한 교체 검토를 띄우지 않았음", pinch: "앱은 이 대타를 검토하지 않았음", run: "앱은 이 대주자를 검토하지 않았음",
  field: "앱은 이 대수비를 검토하지 않았음", other: "교체 종류를 구분하지 못함" };
function ReplayReview({ winProb, mySide, plays, episodes, actualSubs, visited, total, onClose }) {
  const [kindFilter, setKindFilter] = useState("all");
  const rows = useMemo(() => compareReview(episodes, actualSubs), [episodes, actualSubs]);
  const otherN = actualSubs.filter(a => subKindOf(a) === "other").length;
  const shown = kindFilter === "all" ? rows : rows.filter(r => r.kind === kindFilter);
  // 그 타석의 결과와 우리 팀 기준 승리 확률 변화 (투수 교체·대타만 표시. 대주자·대수비는 타석과 직접 관련이 없어 표시하지 않음)
  const paLine = (kind, key) => {
    if (kind !== "pitch" && kind !== "pinch") return null;
    const pl = resultOfEpisode(plays, key); if (!pl) return null;
    const w = winProbForUs(winProb?.get(pl.idx), mySide);
    return <div style={{ color: "var(--text-dim)" }}>그 타석 결과: {koreanPlay(pl)}{w ? <span className="mono" style={{ marginLeft: 6, fontWeight: 700, color: w.added > 0 ? "var(--good)" : w.added < 0 ? "var(--bad)" : "var(--text-dim)" }}>승리 확률 {w.added > 0 ? "+" : ""}{w.added.toFixed(1)}%p ({w.before.toFixed(1)}% → {w.after.toFixed(1)}%)</span> : null}</div>;
  };
  const chip = (t, bg, fg) => <span style={{ fontSize: 11, fontWeight: 700, padding: "2px 7px", borderRadius: 6, background: bg, color: fg, whiteSpace: "nowrap" }}>{t}</span>;
  const btn = (active) => ({ padding: "2px 9px", borderRadius: 8, fontSize: 11.5, border: "1px solid " + (active ? "var(--accent)" : "#D1D6DB"), background: active ? "var(--accent-bg)" : "#fff", color: active ? "var(--accent)" : "var(--text-dim)", cursor: "pointer" });
  return (
    <div className="card" style={{ padding: 16 }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
        <span className="headline" style={{ fontSize: 14 }}>교체 비교 — 앱 검토 vs 실제 감독 (우리 팀)</span>
        <button onClick={onClose} className="tab-btn" style={{ padding: "3px 9px", borderRadius: 8, fontSize: 12, border: "1px solid #D1D6DB", background: "#fff", color: "var(--text-dim)", cursor: "pointer" }}>닫기</button>
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 8, fontSize: 11.5, color: "var(--text-faint)", flexWrap: "wrap" }}>
        보기
        {[["all", "전체"], ...SUB_KINDS.map(([k, l]) => [k, l]), ...(otherN > 0 ? [["other", "기타"]] : [])].map(([k, label]) => (
          <button key={k} onClick={() => setKindFilter(k)} className="tab-btn" style={btn(kindFilter === k)}>{label}</button>
        ))}
      </div>
      {shown.length === 0 ? (
        <div style={{ fontSize: 12, color: "var(--text-faint)" }}>{kindFilter === "all" ? "앱이 교체를 검토한 시점도, 우리 팀의 실제 교체도 기록되지 않았습니다." : "이 종류는 앱 검토도, 실제 교체도 기록되지 않았습니다."}</div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {shown.map((r, i) => {
            if (r.type === "app") {
              const e = r.ep;
              return (
                <div key={i} style={{ display: "flex", gap: 8, alignItems: "flex-start", fontSize: 12.5, borderBottom: "1px solid #F1F3F5", paddingBottom: 6 }}>
                  <span className="mono" style={{ width: 52, color: "var(--text-faint)", flexShrink: 0 }}>{halfKr(e.inning, e.half)}</span>
                  <div style={{ flex: 1, minWidth: 0 }}>
                    <div><b>앱 {SUB_KIND_NAME[e.kind]} 검토</b>: {e.label ? `[${e.label}] ` : ""}{e.curName} → {e.bestName}
                      <span style={{ color: "var(--text-faint)" }}> ({e.outs}아웃{e.lastInning !== e.inning || e.lastHalf !== e.half ? `, ${halfKr(e.lastInning, e.lastHalf)}까지 지속` : ""})</span></div>
                    <div style={{ color: "var(--text-dim)" }}>
                      {r.hit ? <>실제: {r.hit.outName} → {r.hit.inName} ({halfKr(r.hit.inning, r.hit.half)})</> : `실제: ${KEPT_TEXT[e.kind]}`}
                    </div>
                    {paLine(e.kind, e)}
                  </div>
                  {r.hit ? chip("일치", "var(--good-bg)", "var(--good)") : chip("앱만 검토", "#FFF4E6", "#B45309")}
                </div>
              );
            }
            const a = r.act;
            return (
              <div key={i} style={{ display: "flex", gap: 8, alignItems: "flex-start", fontSize: 12.5, borderBottom: "1px solid #F1F3F5", paddingBottom: 6 }}>
                <span className="mono" style={{ width: 52, color: "var(--text-faint)", flexShrink: 0 }}>{halfKr(a.inning, a.half)}</span>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div><b>실제 {SUB_KIND_NAME[r.kind]}</b>: {a.outName} → {a.inName}</div>
                  <div style={{ color: "var(--text-dim)" }}>{MISSED_TEXT[r.kind]}</div>
                  {paLine(r.kind, a)}
                </div>
                {r.kind === "other" ? chip("참고", "#F1F3F5", "var(--text-dim)") : chip("감독만 교체", "var(--bad-bg)", "var(--bad)")}
              </div>
            );
          })}
        </div>
      )}
      {total > 0 && visited < total && (
        <div style={{ fontSize: 11, color: "var(--bad)", fontWeight: 700, marginTop: 10, lineHeight: 1.6 }}>재생한 시점 {visited}/{total}개 — 건너뛴 구간은 앱 검토가 계산되지 않아 "감독만 교체"로 나올 수 있습니다.</div>
      )}
    </div>
  );
}

/* ============================= 메인 앱 ============================= */
export default function App() {
  const leagueAvg = useLeagueAvg();
  const [myTeam, setMyTeam] = useState(null);
  const [oppTeam, setOppTeam] = useState(null);
  const emptyOrder = () => Array.from({ length: 9 }, () => ({ pos: null, player: null }));
  const [myOrder, setMyOrder] = useState(emptyOrder());
  const [oppOrder, setOppOrder] = useState(emptyOrder());
  const [myBench, setMyBench] = useState([]);
  const [myStarter, setMyStarter] = useState(null);
  const [myBullpen, setMyBullpen] = useState([]);
  const [stratRecs, setStratRecs] = useState([]);   // 전략 제안 중 '추천' 항목 (대주자·대수비)
  const [dockOpen, setDockOpen] = useState(true);
  const [tab, setTab] = useState("setup");   // setup | play | sub | savant — 화면 구성만 나눔(계산·상태는 공유, 숨긴 탭도 그대로 유지)
  const effTab = myTeam && oppTeam ? tab : (tab === "savant" || tab === "motion" ? tab : "setup");
  const inGame = effTab === "play" || effTab === "sub";
  const [savantBat, setSavantBat] = useState(null);   // 서번트 탭에서 직접 고른 선수 (null = 현재 타석의 타자/마운드의 투수)
  const [savantPit, setSavantPit] = useState(null);
  const tabShow = (k) => ({ display: effTab === k ? undefined : "none" });
  const [consecMode, setConsecMode] = useState("auto");   // 연투 일수: auto = 경기일 기준 MLB 등판 기록 / manual = 직접 입력
  const [consecInfo, setConsecInfo] = useState("");
  const [oppStarter, setOppStarter] = useState(null);
  const [oppCurrentPitcher, setOppCurrentPitcher] = useState(null);   // 교체로 올라온 상대 투수 (null = 선발이 계속 던지는 중). 라인업의 선발 칸은 그대로 둠
  const [oppBench, setOppBench] = useState([]);
  const [oppBullpen, setOppBullpen] = useState([]);
  const [sit, setSit] = useState({
    inning: 1, outs: 0, scoreUs: 0, scoreThem: 0, first: false, second: false, third: false,
    runner1: null, runner2: null, runner3: null, park: null, half: "top", halfPA: 0,   // halfPA = 이번 이닝 초/말에 이미 끝난 타석 수(0이면 이번 이닝 첫 타석). null=모름
  });
  const [mode, setMode] = useState("offense");
  const [stratFlags, setStratFlags] = useState([]);   // 지금 앱이 검토를 띄운 대주자·대수비 항목 [{kind, key, label, curName, bestName}]
  const onStratFlags = React.useCallback((next) => setStratFlags(prev => (JSON.stringify(prev) === JSON.stringify(next) ? prev : next)), []);
  const [reviewLog, setReviewLog] = useState([]);   // 앱이 교체 검토를 띄운 구간 [{kind, key, curName, bestName, inning, half, outs, lastInning, lastHalf, startSig, lastSig, open}]
  const [winProb, setWinProb] = useState({ pk: null, map: null });   // 타석별 승리 확률 (교체 비교 화면을 열 때 한 번 받음)
  const [replayInfo, setReplayInfo] = useState({ replay: false, atEnd: false, visited: 0, total: 0 });
  const [reviewOpen, setReviewOpen] = useState(false);
  const replayInfoRef = useRef(replayInfo);
  const handleReplayState = (st) => {
    const prev = replayInfoRef.current; replayInfoRef.current = st;
    if (st.replay && !prev.replay) { setReviewLog([]); playsSeenRef.current = new Map(); }              // 리플레이를 새로 시작하면 이전 기록 삭제
    if (!st.replay) setReviewOpen(false);
    else if (st.atEnd && !prev.atEnd) setReviewOpen(true);        // 끝까지 가면 자동으로 비교 표시
    setReplayInfo(st);
  };
  const [unknownRoster, setUnknownRoster] = useState({ mine: { bench: [], pen: [] }, opp: { bench: [], pen: [] } });   // 앱 데이터에 없는 벤치·불펜 선수 [{id,name}] (표시 전용)
  const [unknownPitcher, setUnknownPitcher] = useState({ home: null, away: null });   // 앱 데이터에 없는 투수가 마운드에 있을 때 {name} (수비 팀 기준)
  const [liveCtx, setLiveCtx] = useState(null);   // 불러온 경기 {pk, mySide, away, home, mine}
  useEffect(() => {
    const pk = liveCtx?.pk;
    if (!reviewOpen || !pk || winProb.pk === pk) return undefined;
    let stop = false;
    fetchWinProbability(pk).then(map => { if (!stop) setWinProb({ pk, map }); }).catch(() => { if (!stop) setWinProb({ pk, map: null }); });   // 실패하면 승리 확률 칸만 비움
    return () => { stop = true; };
  }, [reviewOpen, liveCtx?.pk, winProb.pk]);
  const [liveOn, setLiveOn] = useState(false);     // 실시간/리플레이 동기화 중이면 카운트 자동 초기화를 끔
  const [umpId, setUmpId] = useState("");   // 오늘 주심 (경기 내내 유지)
  const [todayMix, setTodayMix] = useState({});   // 실시간/리플레이: { 투수id: { 구종코드: 오늘 던진 수 } }
  const [count, setCount] = useState({ balls: 0, strikes: 0 });   // 현재 타석의 볼카운트 (타자가 바뀌면 0-0 으로)
  const [myBatterIdx, setMyBatterIdx] = useState(0);
  const [oppBatterIdx, setOppBatterIdx] = useState(0);
  const [currentPitcherId, setCurrentPitcherId] = useState(null);
  const [todayLog, setTodayLog] = useState({}); // { [playerId]: [{id, outcome}, ...] } - 직접 지우기 전까지 유지
  const [pitcherTodayLog, setPitcherTodayLog] = useState({}); // { [pitcherId]: [{id, outcome}, ...] } - 그 투수가 오늘 실제로 던진 타석들의 결과
  const [pitchCountLog, setPitchCountLog] = useState({}); // { [pitcherId]: 오늘 누적 투구수 } - 투수별로 따로 저장
  const [boxScore, setBoxScore] = useState({}); // { [playerId]: { rbi, runs, sb } } - 직접 지우기 전까지 유지
  const [pendingFates, setPendingFates] = useState(null); // 지금 고른 타격 결과에 대한 주자별 행선지(수정 가능)
  const [subHistory, setSubHistory] = useState([]); // [{ team, slotIndex, type, outName, inName, inning, half }]
  const [pendingOutcome, setPendingOutcome] = useState(null); // 아직 확정 안 한 타석 결과 (다음 버튼으로 확정)
  const [playHistoryStack, setPlayHistoryStack] = useState([]); // 이전 버튼으로 되돌리기 위한 스냅샷 스택
  const [myRemoved, setMyRemoved] = useState(() => new Set());
  const [oppRemoved, setOppRemoved] = useState(() => new Set());
  const [gameOver, setGameOver] = useState(null); // null이면 진행 중, 아니면 { reason } 형태로 종료 사유 저장

  // 구장(어느 팀 홈인지)과 이닝 초/말이 정해지면 우리 팀이 공격/수비 중인지 자동 판단
  // 초: 원정팀 공격, 홈팀 수비 / 말: 홈팀 공격, 원정팀 수비
  const weAreHome = sit.park != null && myTeam != null && sit.park === myTeam;
  useEffect(() => {
    if (!sit.park || !myTeam) return;
    const weAreBatting = sit.half === "bottom" ? weAreHome : !weAreHome;
    setMode(weAreBatting ? "offense" : "defense");
  }, [sit.park, sit.half, myTeam]);

  const battingTeam = mode === "offense" ? myTeam : oppTeam;
  const battingOrder = mode === "offense" ? myOrder : oppOrder;
  const fieldingOrder = mode === "offense" ? oppOrder : myOrder;
  const fielding = useFielding(fieldingOrder);

  const currentBatter = battingOrder[mode === "offense" ? myBatterIdx : oppBatterIdx]?.player || null;
  const myStaff = useMemo(() => [
    ...(myStarter && !myRemoved.has(myStarter.id) ? [{ player: myStarter, fatigued: false, isStarter: true }] : []),
    ...myBullpen.filter(c => !myRemoved.has(c.player.id)),
  ], [myStarter, myBullpen, myRemoved]);
  const currentMyPitcher = myStaff.find(c => c.player.id === currentPitcherId)?.player || myStarter;
  const currentOppPitcher = oppCurrentPitcher || oppStarter;
  const mySideKey = liveCtx?.mySide || null, oppSideKey = mySideKey ? (mySideKey === "home" ? "away" : "home") : null;
  const unknownOnMound = mySideKey ? unknownPitcher[mode === "offense" ? oppSideKey : mySideKey] : null;   // 마운드의 투수가 데이터에 없으면 추천 선발로 대신하지 않고 비움
  const currentPitcher = unknownOnMound ? null : (mode === "offense" ? currentOppPitcher : currentMyPitcher);
  const unknownBatter = battingOrder[mode === "offense" ? myBatterIdx : oppBatterIdx]?.unknown || null;

  // 타순 회전(3회전 대응력)은 "이 투수가 이 타자를 오늘 몇 번째 상대하는지"를 봐야 함 — 타자가 오늘 다른 투수 상대로 선 타석까지
  // 합쳐서 세면, 투수 교체 직후 갓 올라온 새 투수한테도 엉뚱하게 "3회전 약점"이 붙어버리는 버그가 있었음
  const faceCountToday = (currentBatter && currentPitcher)
    ? (todayLog[currentBatter.id]?.filter(e => e.pitcherId === currentPitcher.id).length || 0) + 1
    : 1;
  const effectiveSit = useMemo(() => ({ ...sit, defenseDelta: fielding.defenseDelta, fielderFactors: fielding.fielderFactors, catcherId: fielding.catcherId, faceCountToday }), [sit, fielding, faceCountToday]);

  const currentBatterId = currentBatter?.id || null;
  // 앱 데이터에 없는 타자도 타석 결과(오늘 기록·주자·아웃카운트)는 입력할 수 있도록 id·이름만 가진 대역을 씀 (예측·추천에는 쓰지 않음)
  const unkPitHand = useUnknownInfo(!currentPitcher && unknownOnMound?.id ? unknownOnMound.id : null).info;   // 데이터 없는 마운드 투수의 손
  const unkBatHand = useUnknownInfo(!currentBatter && unknownBatter?.id ? unknownBatter.id : null).info;       // 데이터 없는 타자의 손
  const logBatter = currentBatter || (unknownBatter ? { id: "u" + unknownBatter.id, name: unknownBatter.name, unknown: true } : null);
  useEffect(() => { if (!liveOn) setCount({ balls: 0, strikes: 0 }); }, [currentBatterId, mode]);
  const currentBatterSlotPos = myOrder[myBatterIdx]?.pos || null;

  const logSub = (team, slotIndex, type, outPlayer, inPlayer) => {
    // "이전" 버튼으로 교체도 함께 되돌릴 수 있도록, 교체 직전 로스터 상태를 같은 되돌리기 스택에 남김
    setPlayHistoryStack(h => [...h, {
      type: "sub",
      sit: { ...sit },
      myOrder, oppOrder, myBench, oppBench, myBullpen, oppBullpen,
      myStarter, oppStarter, currentPitcherId, oppCurrentPitcher,
      myRemoved: new Set(myRemoved), oppRemoved: new Set(oppRemoved),
      subHistory: [...subHistory],
    }]);
    setSubHistory(h => [...h, { team, slotIndex, type, outName: outPlayer ? outPlayer.name.split(",")[0] : "-", inName: inPlayer.name.split(",")[0], inId: inPlayer.id, inning: sit.inning, half: sit.half }]);
  };
  // 대타 확정: 지금 타석의 타자를 벤치 선수로 교체 (원래 선수는 이 경기에서 완전히 빠짐)
  const confirmBatterSub = (newPlayer) => {
    const idx = myBatterIdx;
    const outPlayer = myOrder[idx]?.player;
    setMyOrder(o => o.map((s, i) => i === idx ? { ...s, player: newPlayer } : s));
    if (outPlayer) setMyRemoved(r => new Set([...r, outPlayer.id]));
    setMyBench(b => b.filter(p => p.id !== newPlayer.id));
    logSub(myTeam, idx, "대타", outPlayer, newPlayer);
  };
  // 투수 교체 확정
  const confirmPitcherSub = (newPlayer) => {
    const outPlayer = currentMyPitcher;
    setCurrentPitcherId(newPlayer.id);
    if (outPlayer) setMyRemoved(r => new Set([...r, outPlayer.id]));
    logSub(myTeam, -1, "투수교체", outPlayer, newPlayer);
  };
  // 대주자 확정: 그 주자가 속한 라인업 슬롯을 찾아 교체하고 베이스 위 선수도 갱신
  const confirmPinchRun = (base, newPlayer) => {
    const key = base === "first" ? "runner1" : base === "second" ? "runner2" : "runner3";
    const outPlayer = sit[key];
    const idx = myOrder.findIndex(s => s.player && outPlayer && s.player.id === outPlayer.id);
    if (idx >= 0) setMyOrder(o => o.map((s, i) => i === idx ? { ...s, player: newPlayer } : s));
    setSit(s => ({ ...s, [key]: newPlayer }));
    if (outPlayer) setMyRemoved(r => new Set([...r, outPlayer.id]));
    setMyBench(b => b.filter(p => p.id !== newPlayer.id));
    logSub(myTeam, idx, "대주자", outPlayer, newPlayer);
  };
  // 수비 위치 맞바꾸기 (드래그로 두 포지션 태그를 서로 바꾸는 용도, 벤치 개입 없음)
  const confirmSwapPositions = (posA, posB) => {
    const idxA = myOrder.findIndex(s => s.pos === posA);
    const idxB = myOrder.findIndex(s => s.pos === posB);
    if (idxA < 0 || idxB < 0) return;
    const playerA = myOrder[idxA].player;
    const playerB = myOrder[idxB].player;
    setMyOrder(o => o.map((s, i) => i === idxA ? { ...s, player: playerB } : i === idxB ? { ...s, player: playerA } : s));
    logSub(myTeam, idxA, "위치교환", playerA, playerB);
  };
  const confirmDefenseSub = (pos, newPlayer) => {
    const idx = myOrder.findIndex(s => s.pos === pos);
    const outPlayer = idx >= 0 ? myOrder[idx]?.player : null;
    if (idx >= 0) setMyOrder(o => o.map((s, i) => i === idx ? { ...s, player: newPlayer } : s));
    if (outPlayer) setMyRemoved(r => new Set([...r, outPlayer.id]));
    setMyBench(b => b.filter(p => p.id !== newPlayer.id));
    logSub(myTeam, idx, "대수비", outPlayer, newPlayer);
  };
  // 수비 위치 변경: 다른 자리의 현재 선수(fromPos)를 이 자리(toPos)로 옮기고, 비게 된 fromPos는
  // 벤치에서 그 자리를 커버 가능한 최고 성적 선수로 자동 백필 (없으면 빈 자리로 남고 다음에 경고가 뜸)
  const confirmReposition = (fromPos, toPos) => {
    const fromIdx = myOrder.findIndex(s => s.pos === fromPos);
    const toIdx = myOrder.findIndex(s => s.pos === toPos);
    if (fromIdx < 0) return;
    const mover = myOrder[fromIdx].player;
    const outAtTo = toIdx >= 0 ? myOrder[toIdx].player : null;
    const backfill = myBench.filter(p => fielderPositions(p).includes(fromPos))
      .sort((a, b) => (overallRate(b) ?? 0) - (overallRate(a) ?? 0))[0] || null;
    setMyOrder(o => o.map((s, i) => {
      if (i === toIdx) return { ...s, player: mover };
      if (i === fromIdx) return { ...s, player: backfill };
      return s;
    }));
    if (outAtTo) setMyRemoved(r => new Set([...r, outAtTo.id]));
    if (backfill) setMyBench(b => b.filter(p => p.id !== backfill.id));
    logSub(myTeam, toIdx, "위치변경", outAtTo, mover);
    if (backfill) logSub(myTeam, fromIdx, "대수비(백필)", null, backfill);
  };
  // ---- 상대 팀 교체 함수 (우리 팀과 동일한 방식, 상대 벤치/불펜/라인업에 적용) ----
  const oppConfirmBatterSub = (newPlayer) => {
    const idx = oppBatterIdx;
    const outPlayer = oppOrder[idx]?.player;
    setOppOrder(o => o.map((s, i) => i === idx ? { ...s, player: newPlayer } : s));
    if (outPlayer) setOppRemoved(r => new Set([...r, outPlayer.id]));
    setOppBench(b => b.filter(p => p.id !== newPlayer.id));
    logSub(oppTeam, idx, "대타", outPlayer, newPlayer);
  };
  const oppConfirmPitcherSub = (newPlayer) => {
    const outPlayer = currentOppPitcher;
    setOppCurrentPitcher(newPlayer);
    if (outPlayer) setOppRemoved(r => new Set([...r, outPlayer.id]));
    setOppBullpen(b => b.filter(p => p.id !== newPlayer.id));
    logSub(oppTeam, -1, "투수교체", outPlayer, newPlayer);
  };
  const oppConfirmPinchRun = (base, newPlayer) => {
    const key = base === "first" ? "runner1" : base === "second" ? "runner2" : "runner3";
    const outPlayer = sit[key];
    const idx = oppOrder.findIndex(s => s.player && outPlayer && s.player.id === outPlayer.id);
    if (idx >= 0) setOppOrder(o => o.map((s, i) => i === idx ? { ...s, player: newPlayer } : s));
    setSit(s => ({ ...s, [key]: newPlayer }));
    if (outPlayer) setOppRemoved(r => new Set([...r, outPlayer.id]));
    setOppBench(b => b.filter(p => p.id !== newPlayer.id));
    logSub(oppTeam, idx, "대주자", outPlayer, newPlayer);
  };
  const oppConfirmSwapPositions = (posA, posB) => {
    const idxA = oppOrder.findIndex(s => s.pos === posA);
    const idxB = oppOrder.findIndex(s => s.pos === posB);
    if (idxA < 0 || idxB < 0) return;
    const playerA = oppOrder[idxA].player;
    const playerB = oppOrder[idxB].player;
    setOppOrder(o => o.map((s, i) => i === idxA ? { ...s, player: playerB } : i === idxB ? { ...s, player: playerA } : s));
    logSub(oppTeam, idxA, "위치교환", playerA, playerB);
  };
  const oppConfirmDefenseSub = (pos, newPlayer) => {
    const idx = oppOrder.findIndex(s => s.pos === pos);
    const outPlayer = idx >= 0 ? oppOrder[idx]?.player : null;
    if (idx >= 0) setOppOrder(o => o.map((s, i) => i === idx ? { ...s, player: newPlayer } : s));
    if (outPlayer) setOppRemoved(r => new Set([...r, outPlayer.id]));
    setOppBench(b => b.filter(p => p.id !== newPlayer.id));
    logSub(oppTeam, idx, "대수비", outPlayer, newPlayer);
  };
  const oppConfirmReposition = (fromPos, toPos) => {
    const fromIdx = oppOrder.findIndex(s => s.pos === fromPos);
    const toIdx = oppOrder.findIndex(s => s.pos === toPos);
    if (fromIdx < 0) return;
    const mover = oppOrder[fromIdx].player;
    const outAtTo = toIdx >= 0 ? oppOrder[toIdx].player : null;
    const backfill = oppBench.filter(p => fielderPositions(p).includes(fromPos))
      .sort((a, b) => (overallRate(b) ?? 0) - (overallRate(a) ?? 0))[0] || null;
    setOppOrder(o => o.map((s, i) => {
      if (i === toIdx) return { ...s, player: mover };
      if (i === fromIdx) return { ...s, player: backfill };
      return s;
    }));
    if (outAtTo) setOppRemoved(r => new Set([...r, outAtTo.id]));
    if (backfill) setOppBench(b => b.filter(p => p.id !== backfill.id));
    logSub(oppTeam, toIdx, "위치변경", outAtTo, mover);
    if (backfill) logSub(oppTeam, fromIdx, "대수비(백필)", null, backfill);
  };
  // 지금 실제로 수비/공격 중인 팀이 우리인지 상대인지에 따라 알맞은 벤치·교체 함수를 고름
  const fieldingBenchResolved = mode === "offense" ? oppBench : myBench;
  const battingBenchResolved = mode === "offense" ? myBench : oppBench;
  const fieldingDefenseSub = mode === "offense" ? oppConfirmDefenseSub : confirmDefenseSub;
  const fieldingReposition = mode === "offense" ? oppConfirmReposition : confirmReposition;
  const fieldingSwap = mode === "offense" ? oppConfirmSwapPositions : confirmSwapPositions;
  const battingPinchRun = mode === "offense" ? confirmPinchRun : oppConfirmPinchRun;
  const battingBatterSub = mode === "offense" ? confirmBatterSub : oppConfirmBatterSub;
  // 한 타석 결과 확정: 점수/아웃/주자/타순을 자동으로 다음 상황으로 진행 (3아웃이면 이닝 전환 + 공수 교대)
  const confirmPlayOutcome = (outcomeKey, fates, pitchCountAdd) => {
    if (!logBatter || gameOver) return;
    const resolvedFates = fates || defaultFates(outcomeKey, sit);
    // 되돌리기용 스냅샷 (이 타석 확정 직전 상태)
    setPlayHistoryStack(h => [...h, {
      type: "play",
      sit: { ...sit }, mode, myBatterIdx, oppBatterIdx,
      batterId: logBatter.id, prevLog: [...(todayLog[logBatter.id] || [])],
      pitcherId: currentPitcher?.id, prevPitchCount: currentPitcher ? (pitchCountLog[currentPitcher.id] ?? null) : null,
      prevPitcherTodayLog: currentPitcher ? [...(pitcherTodayLog[currentPitcher.id] || [])] : null,
      prevBoxScore: { ...boxScore }, prevGameOver: gameOver,
    }]);

    const result = applyFates(resolvedFates, sit, logBatter);
    const newOuts = sit.outs + result.outsAdded;
    const inningOver = newOuts >= 3;
    const runs = result.runs;

    setTodayLog(t => ({ ...t, [logBatter.id]: [...(t[logBatter.id] || []), { id: Date.now() + Math.random(), outcome: outcomeKey, pitcherId: currentPitcher?.id || null }] }));
    if (currentPitcher) {
      setPitcherTodayLog(t => ({ ...t, [currentPitcher.id]: [...(t[currentPitcher.id] || []), { id: Date.now() + Math.random(), outcome: outcomeKey }] }));
    }

    if (currentPitcher && pitchCountAdd != null && pitchCountAdd > 0) {
      setPitchCountLog(pc => ({ ...pc, [currentPitcher.id]: (pc[currentPitcher.id] || 0) + pitchCountAdd }));
    }

    // 타점/득점 기록: 실책·병살타·삼중살은 공식 기록상 타점을 인정하지 않습니다
    if (runs > 0) {
      const creditRbi = outcomeKey !== "E" && outcomeKey !== "DP" && outcomeKey !== "TP";
      setBoxScore(b => {
        const next = { ...b };
        for (const scorer of result.scored) {
          const prev = next[scorer.id] || { rbi: 0, runs: 0, sb: 0 };
          next[scorer.id] = { ...prev, runs: prev.runs + 1 };
        }
        if (creditRbi) {
          const prev = next[logBatter.id] || { rbi: 0, runs: 0, sb: 0 };
          next[logBatter.id] = { ...prev, rbi: prev.rbi + runs };
        }
        return next;
      });
    }

    // 경기 종료 판정 (9회 이상에서만): 끝내기 / 홈팀이 앞선 채로 9회 말 생략 / 정규이닝 종료(동점이면 연장으로 자연히 이어짐)
    const newScoreUs = sit.scoreUs + (mode === "offense" ? runs : 0);
    const newScoreThem = sit.scoreThem + (mode === "defense" ? runs : 0);
    const newHomeScore = weAreHome ? newScoreUs : newScoreThem;
    const newAwayScore = weAreHome ? newScoreThem : newScoreUs;
    const walkoff = sit.inning >= 9 && sit.half === "bottom" && newHomeScore > newAwayScore;
    const skipBottom9 = !walkoff && inningOver && sit.half === "top" && sit.inning >= 9 && newHomeScore > newAwayScore;
    const regulationEnd = !walkoff && inningOver && sit.half === "bottom" && sit.inning >= 9 && newHomeScore !== newAwayScore;
    const endNow = walkoff || skipBottom9 || regulationEnd;

    setSit(s => {
      if (skipBottom9) {
        // 9회(혹은 그 이후) 초가 끝난 시점에 홈팀이 이미 앞서 있으면 말 공격 없이 그대로 종료
        return {
          ...s, outs: 0, first: false, second: false, third: false, runner1: null, runner2: null, runner3: null,
          scoreUs: newScoreUs, scoreThem: newScoreThem, halfPA: 0,
        };
      }
      const patch = inningOver
        ? {
            outs: 0, first: false, second: false, third: false, runner1: null, runner2: null, runner3: null,
            inning: s.half === "bottom" ? s.inning + 1 : s.inning, half: s.half === "top" ? "bottom" : "top", halfPA: 0,
          }
        : {
            halfPA: s.halfPA == null ? null : s.halfPA + 1,
            outs: newOuts, first: result.first, second: result.second, third: result.third,
            runner1: result.runner1, runner2: result.runner2, runner3: result.runner3,
          };
      return {
        ...s, ...patch,
        scoreUs: newScoreUs, scoreThem: newScoreThem,
      };
    });

    if (mode === "offense") setMyBatterIdx(i => (i + 1) % 9);
    else setOppBatterIdx(i => (i + 1) % 9);

    if (inningOver && !skipBottom9) setMode(m => (m === "offense" ? "defense" : "offense"));

    if (endNow) {
      setGameOver({
        reason: walkoff ? "끝내기로 경기 종료" : skipBottom9 ? "홈팀이 앞선 채로 9회 말 없이 경기 종료" : "정규이닝 종료",
        homeScore: newHomeScore, awayScore: newAwayScore,
      });
    }
    setPendingOutcome(null);
    setPendingFates(null);
  };
  const [pendingPitchCount, setPendingPitchCount] = useState("");
  // 타석 결과를 "고르는" 단계 — 기본 주자 행선지를 같이 계산해서 pendingFates에 올려둠(사용자가 직접 수정 가능)
  const stagePendingOutcome = (outcomeKey) => {
    setPendingOutcome(outcomeKey);
    setPendingFates(defaultFates(outcomeKey, sit));
  };
  // 타격 결과를 골라둔 상태에서 필드 위 주자를 직접 바꾸면(추가/삭제/이동) 행선지 기본값을 새 누상 상태에 맞춰 다시 계산
  useEffect(() => {
    if (pendingOutcome) setPendingFates(defaultFates(pendingOutcome, sit));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sit.first, sit.second, sit.third, sit.runner1?.id, sit.runner2?.id, sit.runner3?.id]);
  // "다음": 골라둔 결과(+주자 행선지, 투구수)를 확정하고 다음 타석으로 진행
  const advancePlay = () => {
    if (!pendingOutcome || !pendingFates || fateConflicts(pendingFates, sit).length > 0) return;
    const addPitches = pendingPitchCount !== "" && !isNaN(Number(pendingPitchCount)) ? Math.max(0, Math.round(Number(pendingPitchCount))) : null;
    confirmPlayOutcome(pendingOutcome, pendingFates, addPitches);
    setPendingPitchCount("");
  };
  // 도루: 타석 결과와 별개로 언제든 주자를 다음 베이스로 보내고 도루 기록을 남김
  const confirmSteal = (fromBase) => {
    const meta = { first: { occ: "first", key: "runner1", next: "second", nextOcc: "second", nextKey: "runner2" },
                   second: { occ: "second", key: "runner2", next: "third", nextOcc: "third", nextKey: "runner3" } }[fromBase];
    if (!meta) return;
    const runner = sit[meta.key];
    if (!runner || sit[meta.nextOcc]) return; // 다음 베이스가 이미 차있으면 불가
    setPlayHistoryStack(h => [...h, {
      sit: { ...sit }, mode, myBatterIdx, oppBatterIdx,
      batterId: logBatter?.id, prevLog: [...(todayLog[logBatter?.id] || [])],
      pitcherId: currentPitcher?.id, prevPitchCount: currentPitcher ? (pitchCountLog[currentPitcher.id] ?? null) : null,
      prevBoxScore: { ...boxScore },
    }]);
    setSit(s => ({ ...s, [meta.occ]: false, [meta.key]: null, [meta.nextOcc]: true, [meta.nextKey]: runner }));
    setBoxScore(b => { const prev = b[runner.id] || { rbi: 0, runs: 0, sb: 0 }; return { ...b, [runner.id]: { ...prev, sb: prev.sb + 1 } }; });
  };
  // 주자 견제 아웃: 그 베이스의 주자를 아웃시키고 아웃카운트를 1 늘림 (3아웃이면 공수교대 + 경기종료 조건까지 동일하게 판정)
  const confirmPickoff = (base) => {
    const meta = { first: { occ: "first", key: "runner1" }, second: { occ: "second", key: "runner2" }, third: { occ: "third", key: "runner3" } }[base];
    if (!meta || !sit[meta.key] || gameOver) return;
    setPlayHistoryStack(h => [...h, {
      type: "play",
      sit: { ...sit }, mode, myBatterIdx, oppBatterIdx,
      batterId: logBatter?.id, prevLog: [...(todayLog[logBatter?.id] || [])],
      pitcherId: currentPitcher?.id, prevPitchCount: currentPitcher ? (pitchCountLog[currentPitcher.id] ?? null) : null,
      prevBoxScore: { ...boxScore }, prevGameOver: gameOver,
    }]);
    const newOuts = sit.outs + 1;
    const inningOver = newOuts >= 3;
    const homeScore = weAreHome ? sit.scoreUs : sit.scoreThem;
    const awayScore = weAreHome ? sit.scoreThem : sit.scoreUs;
    const skipBottom9 = inningOver && sit.half === "top" && sit.inning >= 9 && homeScore > awayScore;
    const regulationEnd = inningOver && sit.half === "bottom" && sit.inning >= 9 && homeScore !== awayScore;

    setSit(s => {
      if (skipBottom9) {
        return { ...s, outs: 0, first: false, second: false, third: false, runner1: null, runner2: null, runner3: null, halfPA: 0 };
      }
      if (inningOver) {
        return {
          ...s, outs: 0, first: false, second: false, third: false, runner1: null, runner2: null, runner3: null, halfPA: 0,
          inning: s.half === "bottom" ? s.inning + 1 : s.inning, half: s.half === "top" ? "bottom" : "top",
        };
      }
      return { ...s, outs: newOuts, [meta.occ]: false, [meta.key]: null };
    });
    if (inningOver && !skipBottom9) setMode(m => (m === "offense" ? "defense" : "offense"));
    if (skipBottom9 || regulationEnd) {
      setGameOver({ reason: skipBottom9 ? "홈팀이 앞선 채로 9회 말 없이 경기 종료" : "정규이닝 종료", homeScore, awayScore });
    }
  };
  // 보크·폭투: 주자 전원이 한 베이스씩 진루 (3루 주자는 득점). 타자·투구수·아웃카운트는 그대로
  const confirmBalk = () => {
    if (gameOver || !(sit.first || sit.second || sit.third)) return;
    setPlayHistoryStack(h => [...h, {
      type: "play",
      sit: { ...sit }, mode, myBatterIdx, oppBatterIdx,
      batterId: logBatter?.id, prevLog: [...(todayLog[logBatter?.id] || [])],
      pitcherId: currentPitcher?.id, prevPitchCount: currentPitcher ? (pitchCountLog[currentPitcher.id] ?? null) : null,
      prevBoxScore: { ...boxScore }, prevGameOver: gameOver,
    }]);
    const scorer = sit.third ? sit.runner3 : null;
    const runs = sit.third ? 1 : 0;
    if (scorer) {
      setBoxScore(b => { const prev = b[scorer.id] || { rbi: 0, runs: 0, sb: 0 }; return { ...b, [scorer.id]: { ...prev, runs: prev.runs + 1 } }; });
    }
    const newScoreUs = sit.scoreUs + (mode === "offense" ? runs : 0);
    const newScoreThem = sit.scoreThem + (mode === "defense" ? runs : 0);
    const newHomeScore = weAreHome ? newScoreUs : newScoreThem;
    const newAwayScore = weAreHome ? newScoreThem : newScoreUs;
    const walkoff = sit.inning >= 9 && sit.half === "bottom" && newHomeScore > newAwayScore;
    setSit(s => ({
      ...s,
      first: false, runner1: null,
      second: !!s.first, runner2: s.first ? s.runner1 : null,
      third: !!s.second, runner3: s.second ? s.runner2 : null,
      scoreUs: newScoreUs, scoreThem: newScoreThem,
    }));
    if (walkoff) setGameOver({ reason: "끝내기로 경기 종료", homeScore: newHomeScore, awayScore: newAwayScore });
  };
  // "이전": 마지막으로 확정한 타석 결과(+투구수, 타점/득점/도루 기록)를 되돌림
  // 아웃카운트를 손으로 직접 3으로 올렸을 때(개별 타석 결과 입력 없이): 자동으로 공수 교대 + 경기종료 조건까지 동일하게 판정
  const onThirdOut = () => {
    if (gameOver) return;
    const homeScore = weAreHome ? sit.scoreUs : sit.scoreThem;
    const awayScore = weAreHome ? sit.scoreThem : sit.scoreUs;
    const skipBottom9 = sit.half === "top" && sit.inning >= 9 && homeScore > awayScore;
    const regulationEnd = sit.half === "bottom" && sit.inning >= 9 && homeScore !== awayScore;
    setSit(s => skipBottom9
      ? { ...s, outs: 0, first: false, second: false, third: false, runner1: null, runner2: null, runner3: null, halfPA: 0 }
      : {
          ...s, outs: 0, first: false, second: false, third: false, runner1: null, runner2: null, runner3: null, halfPA: 0,
          inning: s.half === "bottom" ? s.inning + 1 : s.inning, half: s.half === "top" ? "bottom" : "top",
        });
    if (!skipBottom9) setMode(m => (m === "offense" ? "defense" : "offense"));
    if (skipBottom9 || regulationEnd) {
      setGameOver({ reason: skipBottom9 ? "홈팀이 앞선 채로 9회 말 없이 경기 종료" : "정규이닝 종료", homeScore, awayScore });
    }
  };
  const undoPlay = () => {
    setPlayHistoryStack(h => {
      if (h.length === 0) return h;
      const last = h[h.length - 1];
      if (last.type === "sub") {
        setSit(last.sit);
        setMyOrder(last.myOrder); setOppOrder(last.oppOrder);
        setMyBench(last.myBench); setOppBench(last.oppBench);
        setMyBullpen(last.myBullpen); setOppBullpen(last.oppBullpen);
        setMyStarter(last.myStarter); setOppStarter(last.oppStarter); setOppCurrentPitcher(last.oppCurrentPitcher ?? null);
        setCurrentPitcherId(last.currentPitcherId);
        setMyRemoved(last.myRemoved); setOppRemoved(last.oppRemoved);
        setSubHistory(last.subHistory);
        return h.slice(0, -1);
      }
      setSit(last.sit);
      setMode(last.mode);
      setMyBatterIdx(last.myBatterIdx);
      setOppBatterIdx(last.oppBatterIdx);
      setTodayLog(t => ({ ...t, [last.batterId]: last.prevLog }));
      setBoxScore(last.prevBoxScore);
      setGameOver(last.prevGameOver ?? null);
      if (last.pitcherId) {
        setPitchCountLog(pc => {
          const next = { ...pc };
          if (last.prevPitchCount == null) delete next[last.pitcherId];
          else next[last.pitcherId] = last.prevPitchCount;
          return next;
        });
        setPitcherTodayLog(t => ({ ...t, [last.pitcherId]: last.prevPitcherTodayLog || [] }));
      }
      setPendingOutcome(null);
      setPendingFates(null);
      return h.slice(0, -1);
    });
  };
  // 라인업을 초기화하면 지금 진행 중이던 경기 상태(이닝/점수/주자/타순/투수선택/오늘기록/실행취소기록)도 함께 초기화합니다
  const lastLiveSigRef = useRef(null);
  const benchTakenRef = useRef({ home: {}, away: {} });   // 라이브 동기화로 벤치에서 라인업에 들어간 선수 (뒤로 돌릴 때 벤치로 복귀시키기 위해)
  const livePitchOutRef = useRef({ home: new Set(), away: new Set() });   // 동기화가 "내려간 투수"로 넣어 둔 id
  const livePitchCountKeysRef = useRef(new Set());
  const lastLiveRef = useRef(null);            // 마지막으로 동기화한 라이브 상태 (검토 구간 기록 때 그 시점의 타자·끝난 타석 수를 읽음)
  const playsSeenRef = useRef(new Map());      // 지금까지 본 완료 타석 {idx: 타석} (리플레이를 되감아도 지우지 않음)
  const resetGameState = () => {
    lastLiveSigRef.current = null;
    benchTakenRef.current = { home: {}, away: {} };
    livePitchOutRef.current = { home: new Set(), away: new Set() };
    livePitchCountKeysRef.current = new Set();
    lastLiveRef.current = null; playsSeenRef.current = new Map();
    setUnknownRoster({ mine: { bench: [], pen: [] }, opp: { bench: [], pen: [] } });
    setOppCurrentPitcher(null);
    setSit(s => ({
      inning: 1, outs: 0, scoreUs: 0, scoreThem: 0, first: false, second: false, third: false,
      runner1: null, runner2: null, runner3: null, park: s.park, half: "top", halfPA: 0,
    }));
    setMyBatterIdx(0);
    setOppBatterIdx(0);
    setCurrentPitcherId(null);
    setTodayLog({});
    setPitcherTodayLog({});
    setPitchCountLog({});
    setBoxScore({});
    setPendingOutcome(null);
    setPendingFates(null);
    setPendingPitchCount("");
    setPlayHistoryStack([]);
    setGameOver(null);
  };
  const resetMyLineup = () => {
    setMyOrder(emptyOrder()); setMyBench([]); setMyStarter(null); setMyBullpen([]);
    setMyRemoved(new Set()); setSubHistory(h => h.filter(e => e.team !== myTeam));
    resetGameState();
  };
  const resetOppLineup = () => {
    setOppOrder(emptyOrder()); setOppStarter(null); setOppBench([]); setOppBullpen([]);
    setOppRemoved(new Set()); setSubHistory(h => h.filter(e => e.team !== oppTeam));
    resetGameState();
  };
  // MLB 경기 불러오기 결과를 앱 상태에 반영 (우리 팀 = mySide). 반환: 사용자에게 보여줄 안내 문구 목록
  const applyGame = (g, mySide, data) => {
    setTab("play");
    const oppSide = mySide === "home" ? "away" : "home";
    const notes = [];
    const startThrows = (side) => {   // 그 팀 선발의 투구손(발표 안 됐거나 앱 데이터에 없으면 추천 선발)
      const sp0 = data[side].starter ? PITCHERS_BY_ID["p" + data[side].starter.id] : null;
      return (sp0 || autoStaff(g[side].team).starter)?.throws || null;
    };
    const build = (side) => {
      const team = g[side].team;
      let { order } = toAppOrder(data[side].lineup, BATTERS_BY_ID);
      if (!data[side].lineup) {
        const oppT = startThrows(side === "home" ? "away" : "home");
        const prev = data[side].prev;
        if (prev?.lineup) {   // 발표 전: 직전 경기 라인업을 기본으로 (빠진 선수만 대체)
          const act = new Set((data[side].roster || []).filter(r => r.hitter).map(r => "b" + r.id));
          const filled = fillLineupGaps(toAppOrder(prev.lineup, BATTERS_BY_ID).order, team, oppT, act);
          order = filled.order;
          notes.push(`${team}: 라인업이 아직 발표되지 않아 직전 경기(${prev.date}) 라인업을 기준으로 채웠습니다${filled.replaced ? ` (오늘 로스터에 없는 ${filled.replaced}명은 같은 포지션 추천 선수로 대체)` : ""}.`);
        } else {
          const auto = autoLineup(team, oppT);
          if (auto) order = auto.order;
          notes.push(`${team}: 라인업이 아직 발표되지 않아 추천 라인업으로 채웠습니다.`);
        }
      }
      const staff = autoStaff(team);
      const sp = data[side].starter ? PITCHERS_BY_ID["p" + data[side].starter.id] : null;
      const unknownStarter = data[side].starter && !sp ? data[side].starter.name : null;
      const unknownStarterId = unknownStarter ? data[side].starter.id : null;
      if (unknownStarter) notes.push(`⚠ ${team} 선발 ${unknownStarter}: 앱 데이터에 없어 "데이터 없음"으로 표시합니다.`);
      if (!data[side].starter) notes.push(`${team}: 선발 투수 미정 → 추천 선발로 채웠습니다.`);
      const starter = unknownStarter ? null : (sp || staff.starter);
      const usedIds = order.map(x => x.player?.id).filter(Boolean);
      const roster = data[side].roster;
      let bench, bullpen, benchUnknown = [], penUnknown = [];
      if (roster && roster.length) {   // 그날 1군 로스터: 라인업에 없는 야수 = 벤치, 선발이 아닌 투수 = 불펜
        bench = roster.filter(r => r.hitter).map(r => BATTERS_BY_ID["b" + r.id]).filter(p => p && !usedIds.includes(p.id))
          .sort((a, b) => (overallRate(b) ?? 0) - (overallRate(a) ?? 0));
        const pit = roster.filter(r => r.pitcher).map(r => PITCHERS_BY_ID["p" + r.id]).filter(p => p && p.id !== starter?.id && roleTag(p) !== "선발");
        bullpen = pit.sort((a, b) => (overallRate(a) ?? 1) - (overallRate(b) ?? 1)).map(p => ({ player: p, fatigued: null, consec: 0 }));
        const lineupUnknownIds = new Set(order.map(x => x.unknown?.id).filter(Boolean));   // 라인업에 이미 "데이터 없음"으로 들어간 선수는 벤치에서 제외
        benchUnknown = roster.filter(r => r.hitter && !r.pitcher && !BATTERS_BY_ID["b" + r.id] && !lineupUnknownIds.has(r.id)).map(r => ({ id: r.id, name: r.name, pos: r.pos }));
        penUnknown = roster.filter(r => r.pitcher && !r.hitter && !PITCHERS_BY_ID["p" + r.id] && r.id !== data[side].starter?.id).map(r => ({ id: r.id, name: r.name }));
      } else {
        bench = BATTERS.filter(p => p.team === team && !usedIds.includes(p.id)).sort((a, b) => (overallRate(b) ?? 0) - (overallRate(a) ?? 0)).slice(0, 4);
        bullpen = staff.bullpen.filter(p => p.id !== starter?.id).map(p => ({ player: p, fatigued: null, consec: 0 }));
        notes.push(`${team}: 1군 로스터를 불러오지 못해 벤치·불펜은 추천 구성으로 채웠습니다.`);
      }
      return { team, order, starter, bench, bullpen, unknownStarter, unknownStarterId, benchUnknown, penUnknown };
    };
    const mine = build(mySide), opp = build(oppSide);
    resetGameState();
    setReviewLog([]);
    setUnknownPitcher({ [mySide]: mine.unknownStarter ? { name: mine.unknownStarter, id: mine.unknownStarterId } : null, [oppSide]: opp.unknownStarter ? { name: opp.unknownStarter, id: opp.unknownStarterId } : null });
    setUnknownRoster({ mine: { bench: mine.benchUnknown, pen: mine.penUnknown }, opp: { bench: opp.benchUnknown, pen: opp.penUnknown } });
    setSubHistory([]); setMyRemoved(new Set()); setOppRemoved(new Set());
    setMyTeam(mine.team); setOppTeam(opp.team);
    setMyOrder(mine.order); setMyStarter(mine.starter); setMyBench(mine.bench); setMyBullpen(mine.bullpen);
    setOppOrder(opp.order); setOppStarter(opp.starter); setOppBench(opp.bench); setOppBullpen(opp.bullpen);
    setSit(s => ({ ...s, park: g.home.team, half: "top" }));
    if (g.umpire && UMPIRE_ZONES[String(g.umpire.id)]) { setUmpId(String(g.umpire.id)); notes.push(`주심: ${g.umpire.name}`); }
    else if (g.umpire) notes.push(`주심: ${g.umpire.name} (존 경향 데이터 없음)`);
    else notes.push("주심: 아직 발표되지 않았습니다.");
    setLiveCtx({ pk: g.pk, date: g.date || null, season: Number(String(g.date || "").slice(0, 4)) || new Date().getFullYear(), mySide, away: g.away.team, home: g.home.team, mine: mine.team });
    return notes;
  };
  // 라이브/리플레이 응답을 앱 상태에 반영: 이닝·점수·아웃·주자·카운트·타자·투수·투구수·교체
  const liveBoxRef = useRef({});
  const applyLive = (live) => {
    if (!liveCtx || !live) return;
    // 리플레이를 뒤로 돌리면: 아직 일어나지 않은 시점의 교체 기록은 지우고, 되돌아가는 로스터 변화는 새 교체로 기록하지 않음
    const backward = lastLiveSigRef.current != null && live.sig < lastLiveSigRef.current;
    lastLiveSigRef.current = live.sig;
    lastLiveRef.current = live;
    for (const pl of live.plays || []) playsSeenRef.current.set(pl.idx, pl);
    if (backward) setSubHistory(h => h.some(e => e.sig != null && e.sig > live.sig) ? h.filter(e => e.sig == null || e.sig <= live.sig) : h);
    if (backward) setReviewLog(l => (l.some(e => e.startSig > live.sig || e.lastSig > live.sig) ? l.filter(e => e.startSig <= live.sig).map(e => (e.lastSig > live.sig ? { ...e, lastSig: live.sig } : e)) : l));
    const mySide = liveCtx.mySide, oppSide = mySide === "home" ? "away" : "home";
    const battingSide = live.top ? "away" : "home";
    const weBat = battingSide === mySide;
    const runs = (side) => (side === "home" ? live.homeRuns : live.awayRuns);
    const runner = (id) => (id != null ? (BATTERS_BY_ID["b" + id] || null) : null);
    setSit(s => ({
      ...s, inning: live.inning, half: live.top ? "top" : "bottom", outs: live.outs,
      halfPA: Array.isArray(live.plays) ? live.plays.filter(p => p.inning === live.inning && p.top === live.top).length : null, scoreUs: runs(mySide), scoreThem: runs(oppSide),
      first: live.runners.first != null, second: live.runners.second != null, third: live.runners.third != null,
      runner1: runner(live.runners.first), runner2: runner(live.runners.second), runner3: runner(live.runners.third),
    }));
    setCount({ balls: live.balls, strikes: live.strikes });
    setTodayMix(live.todayMix || {});
    // 라인업(교체·수비 이동) 동기화
    const syncOrder = (side, order, setOrder, bench, setBench, setRemoved, team) => {
      const cur = live.order[side];
      if (!cur) return;
      const next = order.map(x => ({ ...x })); const removed = []; const entered = []; const log = []; let changed = false;
      cur.slice(0, 9).forEach((c, i) => {
        const have = order[i]?.player;
        if (have && have.id === "b" + c.id) {
          if (c.pos && c.pos !== order[i].pos) { next[i] = { ...next[i], pos: c.pos }; changed = true; }
          return;
        }
        const np = BATTERS_BY_ID["b" + c.id] || null;
        if (!np && !have && order[i]?.unknown?.id === c.id) {   // 이미 "데이터 없음"으로 표시 중이면 다시 쓰지 않음
          if (c.pos && c.pos !== order[i].pos) { next[i] = { ...next[i], pos: c.pos }; changed = true; }
          return;
        }
        next[i] = { pos: c.pos ?? order[i]?.pos ?? null, player: np, unknown: np ? null : { id: c.id, name: c.name } };
        changed = true;
        if (have) removed.push(have.id);
        if (np) entered.push(np.id);
        if (np || have) log.push({ team, slotIndex: i, type: "교체(라이브)", outName: have ? have.name.split(",")[0] : "-", inName: np ? np.name.split(",")[0] : c.name, inning: live.inning, half: live.top ? "top" : "bottom", sig: live.sig, batterId: live.batterId ?? null, paDone: live.plays?.length ?? null,
          subKind: classifySub({ weBat: side === battingSide, newId: c.id, batterId: live.batterId, runnerIds: Object.values(live.runners || {}).filter(x => x != null), oldPos: order[i]?.pos, newPos: c.pos }) });
      });
      if (!changed) return;
      setOrder(next);
      const taken = benchTakenRef.current[side];
      const leftP = removed.map(id => BATTERS_BY_ID[id]).filter(Boolean);
      const enteredP = entered.map(id => BATTERS_BY_ID[id]).filter(Boolean);
      if (!backward) for (const id of entered) { const bp = bench.find(p => p.id === id); if (bp) taken[id] = bp; }
      // 뒤로 돌릴 때: 지금 라인업에 없는 "벤치에서 올라갔던 선수"는 모두 벤치로 복귀 (교체가 여러 단계 건너뛰어 되돌아가는 경우 포함)
      const curIds = new Set(next.map(x => x.player?.id).filter(Boolean));
      const back = backward ? Object.values(taken).filter(p => !curIds.has(p.id)) : [];
      const ch = { left: backward ? [...leftP, ...back.filter(p => !leftP.some(x => x.id === p.id))] : leftP, entered: enteredP, backward };
      setRemoved(r => removedAfter(r, taken, ch));
      setBench(b => benchAfter(b, taken, ch));
      if (log.length && !backward) setSubHistory(h => [...h, ...log]);
    };
    syncOrder(mySide, myOrder, setMyOrder, myBench, setMyBench, setMyRemoved, myTeam);
    syncOrder(oppSide, oppOrder, setOppOrder, oppBench, setOppBench, setOppRemoved, oppTeam);
    // 지금 타석의 타자 위치 (API의 타순 기준)
    const idx = (live.order[battingSide] || []).findIndex(c => c.id === live.batterId);
    if (idx >= 0) (weBat ? setMyBatterIdx : setOppBatterIdx)(idx);
    // 투수: 이미 내려간 투수는 후보에서 제외, 현재 투수 지정
    const pitchersOut = (side) => (live.pitchers[side] || []).filter(id => id !== live.pitcherId).map(id => "p" + id);
    // 이닝이 막 끝난 직후(3아웃)에는 피드가 다음 이닝의 투수(반대 팀)를 먼저 내려주므로, 수비 팀 명단에 없는 투수는 무시
    const defKey = live.top ? "home" : "away", atkKey = live.top ? "away" : "home";
    const pitcherOfOtherTeam = live.pitcherId != null && (live.pitchers[atkKey] || []).includes(live.pitcherId) && !(live.pitchers[defKey] || []).includes(live.pitcherId);
    const curP = live.pitcherId != null && !pitcherOfOtherTeam ? PITCHERS_BY_ID["p" + live.pitcherId] : null;
    // 교체 기록: 기록(subHistory)에 남은 마지막 투수가 지금 투수와 다르면 교체로 적음. 데이터에 없는 투수도 피드의 이름으로 기록하고,
    // 리플레이를 되돌리면 기록이 먼저 그 시점으로 정리되므로 다시 앞으로 갈 때 같은 교체가 다시 기록됨
    const inName = curP ? curP.name.split(",")[0] : (live.pitcherName || "").split(" ").slice(1).join(" ") || live.pitcherName;
    const logPitcherChange = (team, startP) => {
      if (backward || live.pitcherId == null || pitcherOfOtherTeam || !inName) return;
      const inId = "p" + live.pitcherId;
      setSubHistory(h => {
        const mine = h.filter(e => e.team === team && e.slotIndex === -1 && e.inId);
        const last = mine[mine.length - 1];
        const prevId = last ? last.inId : startP?.id, prevName = last ? last.inName : startP?.name.split(",")[0];
        if (!prevId || prevId === inId) return h;
        return [...h, { team, slotIndex: -1, type: "교체(라이브)", outName: prevName, inName, inId, inning: live.inning, half: live.top ? "top" : "bottom", sig: live.sig, batterId: live.batterId ?? null, paDone: live.plays?.length ?? null }];
      });
    };
    if (oppSide === (live.top ? "home" : "away")) {   // 상대 팀이 수비 중 = 상대 투수가 현재 투수
      logPitcherChange(oppTeam, oppStarter);
      if (curP && !oppStarter) setOppStarter(curP);
      else if (curP && curP.id !== currentOppPitcher?.id) setOppCurrentPitcher(curP.id === oppStarter.id ? null : curP);
    } else {                                           // 우리 팀이 수비 중
      logPitcherChange(myTeam, myStarter);
      if (curP) {
        if (curP.id !== myStarter?.id && !myBullpen.some(c => c.player.id === curP.id)) setMyBullpen(b => [...b, { player: curP, fatigued: null, consec: 0, liveAdded: true }]);
        setCurrentPitcherId(curP.id);
      }
    }
    const defSide = live.top ? "home" : "away";
    if (live.pitcherId != null && !pitcherOfOtherTeam) {
      const nm0 = curP ? null : (live.pitcherName || "이름 미확인");
      setUnknownPitcher(u => ((u[defSide]?.name || null) === nm0 && (u[defSide]?.id ?? null) === (nm0 ? live.pitcherId : null) ? u : { ...u, [defSide]: nm0 ? { name: nm0, id: live.pitcherId } : null }));
    }
    const outIds = pitchersOut(defSide);
    // 이미 내려간 투수는 후보에서 제외하되, 지금 던지는 투수는 (리플레이를 뒤로 돌렸을 때 등) 이전에 제외돼 있었더라도 다시 복귀시킴
    if (!pitcherOfOtherTeam) {
      const prevOut = livePitchOutRef.current[defSide];
      const want = new Set(outIds.filter(id => !(curP && id === curP.id)));
      livePitchOutRef.current[defSide] = want;
      (defSide === mySide ? setMyRemoved : setOppRemoved)(r => pitchersOutAfter(r, prevOut, want, curP ? curP.id : null).removed);
    }
    // 뒤로 돌린 시점에 아직 던지지 않은 투수가 우리 불펜 후보에 동기화로 추가돼 있었다면 다시 뺌 (선발·수동 추가분은 유지)
    if (backward && defSide === mySide && !pitcherOfOtherTeam) {
      const seen = new Set([...(live.pitchers[mySide] || []), live.pitcherId].filter(x => x != null).map(x => "p" + x));
      setMyBullpen(b => b.filter(c => !c.liveAdded || seen.has(c.player.id)));
    }
    const pc = {};
    for (const [id, n] of Object.entries(live.pitchCounts)) pc["p" + id] = n;
    const prevCountKeys = livePitchCountKeysRef.current;
    livePitchCountKeysRef.current = new Set(Object.keys(pc));
    setPitchCountLog(prev => liveCountsAfter(prev, prevCountKeys, pc).counts);
    // 타석별 결과(오늘 폼)·타점·득점·도루 동기화: "live-" 항목만 매번 통째로 교체(수동 입력은 유지)
    if (live.plays) {
      const sm = summarizePlays(live.plays);
      const isLive = e => typeof e.id === "string" && e.id.startsWith("live-");
      const rebuild = (log, field) => {
        const next = {};
        for (const [k, arr] of Object.entries(log)) { const keep = arr.filter(e => !isLive(e)); if (keep.length) next[k] = keep; }
        for (const en of sm.entries) {
          const k = field === "b" ? "b" + en.batterId : "p" + en.pitcherId;
          if (field === "b" ? en.batterId == null : en.pitcherId == null) continue;
          const rec = field === "b" ? { id: en.id, outcome: en.key, pitcherId: en.pitcherId != null ? "p" + en.pitcherId : null } : { id: en.id, outcome: en.key };
          next[k] = [...(next[k] || []), rec];
        }
        return next;
      };
      setTodayLog(t => rebuild(t, "b"));
      setPitcherTodayLog(t => rebuild(t, "p"));
      const prevBox = liveBoxRef.current, nextBox = {};
      for (const [id, v] of Object.entries(sm.box)) nextBox["b" + id] = v;
      setBoxScore(b => {
        const out = { ...b };
        for (const [k, v] of Object.entries(prevBox)) { const cur = out[k] || { rbi: 0, runs: 0, sb: 0 }; out[k] = { rbi: Math.max(0, cur.rbi - v.rbi), runs: Math.max(0, cur.runs - v.runs), sb: Math.max(0, cur.sb - v.sb) }; }
        for (const [k, v] of Object.entries(nextBox)) { const cur = out[k] || { rbi: 0, runs: 0, sb: 0 }; out[k] = { rbi: cur.rbi + v.rbi, runs: cur.runs + v.runs, sb: cur.sb + v.sb }; }
        return out;
      });
      liveBoxRef.current = nextBox;
      if (sm.unmapped) console.warn(`[live] 분류 불가 타석 ${sm.unmapped}건`);
    }
    if (live.state === "Final") setGameOver({ reason: "경기 종료", homeScore: live.homeRuns, awayScore: live.awayRuns });
    else setGameOver(null);
  };
  const rows = useMemo(() => {
    if (mode === "offense") {
      if (!currentPitcher && unknownOnMound && unkPitHand?.throws && currentBatter) {
        // 상대 투수가 데이터 없음: 투수 모델은 못 쓰므로 '그 투수 손 상대 스플릿'만으로 현재 타자와 벤치 후보를 같은 기준으로 비교
        const th = unkPitHand.throws;
        const list = [{ player: currentBatter, isCurrent: true }, ...myBench.map(p => ({ player: p, isCurrent: false }))];
        return list.map(c => {
          const v = shrinkSplit(c.player.splits?.[th], c.player)?.xwoba ?? null;
          const eligible = c.isCurrent || pinchHitEligible(c.player, currentBatterSlotPos, myBench, myOrder, myBatterIdx);
          return { ...c.player, isCurrent: c.isCurrent, eligible, proj: v, combinedValue: v, splitOnly: true, park: null, split: null, model: null, bvp: null };
        }).sort((a, b) => (b.proj ?? 0) - (a.proj ?? 0));
      }
      if (!currentPitcher || (!currentBatter && !unknownBatter)) return [];
      // 현재 타자가 데이터 없음이면 현재 값은 비교 기준으로 쓸 수 없으니 벤치 후보만 상대 투수 기준 예상 xwOBA로 보여줌
      const list = [...(currentBatter ? [{ player: currentBatter, isCurrent: true }] : []), ...myBench.map(p => ({ player: p, isCurrent: false }))];
      return list.map(c => {
        const proj = combinedProjection(c.player, currentPitcher, leagueAvg, effectiveSit);
        const eligible = c.isCurrent || pinchHitEligible(c.player, currentBatterSlotPos, myBench, myOrder, myBatterIdx);
        let value = proj.value;
        let pinchHitApplied = null;
        if (!c.isCurrent && value != null) {
          const bp = BATTER_PROFILE2[rawId(c.player)];
          if (bp && bp.pinchHitDelta != null) { value = Math.round((value + bp.pinchHitDelta) * 1000) / 1000; pinchHitApplied = bp.pinchHitDelta; }
        }
        // 상대 투수의 오늘 누적 투구수는 투수별로 저장되어 있으므로 그대로 조회해서 반영합니다
        const pc = applyPitchCountFatigue(currentPitcher, pitchCountLog, value);
        value = pc.value;
        // 오늘 타석 기록은 후보(타자)별로 다르므로 각자 자신의 기록만 반영합니다
        const tf = applyTodayForm(c.player, todayLog, value);
        value = tf.value;
        // 상대 투수의 오늘 실제 투구 내용도 반영 (최근 타석일수록 더 크게)
        const ptf = applyPitcherTodayForm(currentPitcher, pitcherTodayLog, value);
        value = ptf.value;
        value = calibrateProj(value, leagueAvg);
        return { ...c.player, isCurrent: c.isCurrent, eligible, proj: value, combinedValue: proj.value, park: proj.park, split: proj.split, model: proj.model, bvp: proj.bvp, ttopApplied: proj.ttopApplied, armAnglePlatoonApplied: proj.armAnglePlatoonApplied, armAngleIsOpposite: proj.armAngleIsOpposite, pitchCountApplied: pc.applied, todayFormApplied: tf.applied, todayStats: tf.stats, pitcherTodayFormApplied: ptf.applied, pitcherTodayCap: ptf.cap, pitcherTodayStats: ptf.stats, runnerAdj: proj.runnerAdj, pinchHitApplied, defenseApplied: proj.defenseApplied, defenseWeighted: proj.defenseWeighted, dpDetail: proj.dpDetail };
      }).sort((a, b) => (b.proj ?? 0) - (a.proj ?? 0));
    } else {
      if (!currentBatter && unknownBatter && unkBatHand?.bats) {
        // 상대 타자가 데이터 없음: 그 타자의 타석 방향 상대 스플릿(투수 쪽 허용 xwOBA)만으로 투수 후보를 같은 기준으로 비교
        const activeId = currentPitcherId || myStarter?.id;
        const saveOk = saveSituation(sit);   // 마무리는 세이브 상황에서만 후보 (src/saveRule.js)
        return myStaff.map(c => {
          const saveBlocked = !c.isStarter && c.player.id !== activeId && PITCHER_PROFILE2[rawId(c.player)]?.role === "마무리" && !saveOk;
          const side = effectiveBatSide({ bats: unkBatHand.bats }, c.player.throws);
          const v = shrinkSplit(c.player.splits?.[side], c.player)?.xwoba ?? null;
          const avail = availOf(c);
          return { ...c.player, fatigued: avail?.level === "rest", avail, consec: c.consec || 0, isStarterRow: !!c.isStarter, eligible: !saveBlocked, saveBlocked, isCurrent: c.player.id === activeId, proj: v, sel: v, combinedValue: v, splitOnly: true, park: null, split: null, model: null, bvp: null };
        }).sort((a, b) => (a.sel ?? 1) - (b.sel ?? 1));
      }
      if (!currentBatter) return [];
      const activePitcherId = currentPitcherId || myStarter?.id;
      const saveOk = saveSituation(sit);   // 마무리는 세이브 상황에서만 후보 (src/saveRule.js)
      // 새 이닝 시작 시점에는 다음 세 타자 기준 평균도 함께 계산 (이닝 중간은 지금 타자 한 명만)
      const nexts = isInningStart(sit) ? [0, 1, 2].map(k => oppOrder[(oppBatterIdx + k) % 9]?.player).filter(Boolean) : [];
      const projVs = (b, pitcher) => {
        const pr = combinedProjection(b, pitcher, leagueAvg, effectiveSit);
        if (pr.value == null) return null;
        let v = applyPitchCountFatigue(pitcher, pitchCountLog, pr.value).value;
        v = applyTodayForm(b, todayLog, v).value;
        v = applyPitcherTodayForm(pitcher, pitcherTodayLog, v).value;
        return calibrateProj(v, leagueAvg);
      };
      return myStaff.map(c => {
        let proj3 = null;
        if (nexts.length >= 2) { const vs = nexts.map(b => projVs(b, c.player)).filter(v => v != null); if (vs.length === nexts.length) proj3 = vs.reduce((a, b) => a + b, 0) / vs.length; }
        const proj = combinedProjection(currentBatter, c.player, leagueAvg, effectiveSit);
        const isCurrent = c.player.id === activePitcherId;
        const saveBlocked = !c.isStarter && !isCurrent && PITCHER_PROFILE2[rawId(c.player)]?.role === "마무리" && !saveOk;
        let value = proj.value;
        // 투구수는 투수별로 저장되어 있어 각자 자기 기록만 조회되므로, 아직 등판 전인 후보는 자연히 영향이 없습니다
        const pc = applyPitchCountFatigue(c.player, pitchCountLog, value);
        value = pc.value;
        const pcApplied = pc.applied;
        // 상대 타자는 모든 투수 후보에 걸쳐 항상 동일한 한 명이므로, 오늘 기록은 그대로 전원에게 적용해도 됩니다
        const tf = applyTodayForm(currentBatter, todayLog, value);
        value = tf.value;
        // 이 투수 후보 본인의 오늘 실제 투구 내용 (아직 등판 전이면 기록이 없어 자연히 영향 없음)
        const ptf = applyPitcherTodayForm(c.player, pitcherTodayLog, value);
        value = ptf.value;
        value = calibrateProj(value, leagueAvg);
        const avail = availOf(c); const effFatigued = avail?.level === "rest";
        return { ...c.player, fatigued: effFatigued, avail, consec: c.consec || 0, isStarterRow: !!c.isStarter, eligible: !saveBlocked, saveBlocked, isCurrent, proj: value, proj3, sel: proj3 != null ? proj3 : value, combinedValue: proj.value, park: proj.park, split: proj.split, model: proj.model, bvp: proj.bvp, ttopApplied: proj.ttopApplied, armAnglePlatoonApplied: proj.armAnglePlatoonApplied, armAngleIsOpposite: proj.armAngleIsOpposite, pitchCountApplied: pcApplied, todayFormApplied: tf.applied, todayStats: tf.stats, pitcherTodayFormApplied: ptf.applied, pitcherTodayCap: ptf.cap, pitcherTodayStats: ptf.stats, runnerAdj: proj.runnerAdj, defenseApplied: proj.defenseApplied, defenseWeighted: proj.defenseWeighted };
      }).sort((a, b) => (a.sel ?? 1) - (b.sel ?? 1));
    }
  }, [mode, myOrder, myBatterIdx, currentBatter, unknownBatter, unknownOnMound, unkPitHand, unkBatHand, currentPitcher, myBench, myStaff, currentPitcherId, myStarter, leagueAvg, effectiveSit, currentBatterSlotPos, sit, todayLog, pitchCountLog, pitcherTodayLog, oppOrder, oppBatterIdx]);

  // 다음 타석 미리보기·불펜 전체 비교표: 위 후보표와 같은 예측(combinedProjection + 투구수·오늘 기록 보정)을 다음 타순 타자에게 적용
  const projVsNow = (b, pitcher) => {
    if (!b || !pitcher) return null;
    const pr = combinedProjection(b, pitcher, leagueAvg, effectiveSit);
    if (pr.value == null) return null;
    let v = applyPitchCountFatigue(pitcher, pitchCountLog, pr.value).value;
    v = applyTodayForm(b, todayLog, v).value;
    v = applyPitcherTodayForm(pitcher, pitcherTodayLog, v).value;
    return calibrateProj(v, leagueAvg);
  };
  const nextPreview = useMemo(() => {
    const order = mode === "offense" ? myOrder : oppOrder;
    const idx = mode === "offense" ? myBatterIdx : oppBatterIdx;
    const ni = (idx + 1) % 9, slot = order[ni];
    if (!slot || (!slot.player && !slot.unknown)) return null;
    const batter = slot.player || null;
    const pitcher = currentPitcher;
    const out = { mode, slotNo: ni + 1, pos: slot.pos || null, batter, unknown: slot.unknown || null, pitcher, proj: batter && pitcher ? projVsNow(batter, pitcher) : null, curProj: currentBatter && pitcher ? projVsNow(currentBatter, pitcher) : null, curName: currentBatter ? currentBatter.name.split(",")[0] : null, pinch: [] };
    if (mode === "defense" && batter) {   // 수비면 다음 타자를 상대할 우리 투수 후보 (후보표와 같은 기준: 휴식 권장·세이브 상황 아닌 마무리 제외), 예상 xwOBA 낮은 순
      out.pinch = rows.filter(r => !r.isCurrent && !r.fatigued && r.eligible).map(r => ({ ...r, proj: projVsNow(batter, r) })).filter(r => r.proj != null).sort((a, b) => a.proj - b.proj).slice(0, 4);
    } else if (batter && pitcher) {   // 공격이면 우리 벤치에서 다음 타자의 대타 후보
      const bench = myBench;
      out.pinch = bench.filter(c => pinchHitEligible(c, slot.pos || null, bench, order, ni)).map(c => {
        let v = projVsNow(c, pitcher);
        const bp = BATTER_PROFILE2[rawId(c)];
        if (v != null && bp && bp.pinchHitDelta != null) v = Math.round((v + bp.pinchHitDelta) * 1000) / 1000;
        return { ...c, proj: v };
      }).filter(c => c.proj != null).sort((a, b) => b.proj - a.proj).slice(0, 3);
    }
    return out;
  }, [mode, rows, myOrder, oppOrder, myBatterIdx, oppBatterIdx, currentBatter, currentPitcher, myBench, leagueAvg, effectiveSit, todayLog, pitchCountLog, pitcherTodayLog]);

  const current = rows.find(r => r.isCurrent);
  const alternatives = rows.filter(r => !r.isCurrent && !r.fatigued && r.eligible);
  // 9회부터 세이브 상황이면 (마무리가 아닌 투수가 던지는 중에) 가용한 마무리 투수 교체를 무조건 추천 (점수·개선폭 기준과 무관)
  const isCloserRow = (r) => PITCHER_PROFILE2[rawId(r)]?.role === "마무리";
  const closerForce = mode === "defense" && sit.inning >= 9 && saveSituation(sit) && !!current && !isCloserRow(current) && alternatives.some(isCloserRow);
  const best = closerForce ? alternatives.find(isCloserRow) : alternatives[0];
  const lv = leverage(sit, mode);
  // 투수 교체·대타 검토는 상황 중요도 8점 이상(= 단계 '높음' 이상, LI 2.0 이상 = 일반적인 High 기준)
  // (대타 8점·벤치 이득 0.02 초과: 발동 1.0%, 정밀도 11.7% — 32번 백테스트)
  const minScore = 8;
  const minInning = mode === "offense" ? 5 : 3; // 실제로도 이보다 이른 이닝엔 대타/투수교체를 거의 고려하지 않음
  const pcGuide = mode === "defense" && current ? pitchCountGuidance(current, pitchCountLog) : null;
  const highPitchBoost = pcGuide && (pcGuide.level === "많음" || pcGuide.level === "최다권");
  // 투구수 말고도 "지금 이 투수가 실제로 흔들리고 있다"는 다른 신호들도 같이 봄
  //  - 오늘 실제 투구 내용이 평소보다 뚜렷하게 나쁨 (오늘 기록 반영분이 불리한 쪽으로 큼)
  //  - 오늘 타순 3회전째라 페이드가 뚜렷함
  const todayBad = mode === "defense" && current?.pitcherTodayFormApplied != null && current.pitcherTodayFormApplied >= 0.67 * (current.pitcherTodayCap ?? 0.03);   // 상한(선발 0.02·불펜 0.01)의 2/3 이상 = 예전 기준 0.02/0.03
  const fadingTtop = mode === "defense" && current?.ttopApplied != null;   // 3회전째(투수별 페널티 크기는 실제 교체와 무관해 구분하지 않음)
  // 상황 중요도가 낮아도 교체를 검토할 만한 '강한' 신호인지: 투구수가 많을 때만.
  // 오늘 부진·3회전 페이드는 이미 현재 투수의 예상 xwOBA에 반영되어 대안과의 차이를 키우고, 실제 교체와의 연관도 없어(30번 AUC 0.45~0.52)
  // 우회 조건·요구 개선폭 완화에는 쓰지 않고 문구로만 안내함(같은 신호를 두 번 세지 않음).
  // 선발이 5회 전이고 투구수도 많지 않다면 우회하지 않음(아직 내릴 이유가 부족).
  const earlyStarterLowPitch = pcGuide?.role === "선발" && sit.inning < 5 && !highPitchBoost;
  // 불펜은 새 이닝 첫 타석(아웃 0·주자 없음)에서 실제 교체가 몰림(새 이닝 교체율 56%, 이닝 중간 4.7% — 42번 백테스트).
  // 그 순간엔 투구수가 15구 이상이면 후보로 올림(이닝 도중 조건은 그대로). 대안 개선폭 기준은 평소(0.02) 유지.
  // 이번 이닝 첫 타석인지: 앱이 센 '이번 이닝 끝난 타석 수'(halfPA)가 있으면 그대로(선두타자 홈런 직후 다음 타자는 해당 안 됨),
  // 모를 때(이닝/초말을 손으로 바꾼 직후)만 '아웃 0·주자 없음'으로 근사
  const atInningStart = isInningStart(sit);
  const newInningPull = mode === "defense" && !!pcGuide && !!pcGuide.role && pcGuide.role !== "선발" && atInningStart && pcGuide.n >= 15 && !highPitchBoost;
  const distressBypass = (!earlyStarterLowPitch && highPitchBoost) || newInningPull;
  // 선발 교체는 투구수·이닝·상황중요도를 따로따로 끊어서 보지 않고 함께 봄: 투구수가 적고 이닝도 이르면
  // "바꿀 만한 이유"로 요구하는 xwOBA 개선폭을 크게 잡되, 완전히 막지는 않음(매치업이 정말 나쁘면 그래도 추천될 수 있게).
  // 반대로 투구수가 많이 쌓였거나 이닝이 깊어지면(둘 중 하나만 충족해도) 요구치가 다시 평소 수준으로 내려옴.
  // 투구수에 더 큰 비중(0.7)을 두고, 100구 경계에서 뚝 끊기지 않도록 전부 연속값으로만 계산함(이산적인 '많음' 판정은 안 씀)
  const STARTER_FULL_PITCHES = PITCH_LEVEL_THRESHOLDS["선발"].avg; // 80 — 고정 기준표와 일치시킴
  const STARTER_FULL_INNING = 7;
  let marginThreshold = 0.02;
  if (pcGuide && pcGuide.role === "선발") {
    const pitchRatio = Math.max(pcGuide.n / STARTER_FULL_PITCHES, 0.12); // 상한 없음: 투구수가 계속 늘수록 계속 더 낮아짐
    const inningRatio = Math.max(sit.inning / STARTER_FULL_INNING, 0.3);
    const combinedRatio = Math.pow(pitchRatio, 0.7) * Math.pow(inningRatio, 0.3); // 가중기하평균: 투구수 비중 70%
    marginThreshold = Math.min(0.02 / combinedRatio, 0.12);
  } else if (highPitchBoost) {
    marginThreshold = 0.01;
  }
  // 선발이 5회 미만이면 "상황 중요도가 높다"는 이유만으로는 교체를 거의 추천하지 않도록 함
  // (실제로도 초반 잼은 웬만하면 선발로 버팀) — 대신 투구수가 많이 쌓인 경우는 이닝과 무관하게 그대로 작동
  const effectiveMinScore = (pcGuide?.role === "선발" && sit.inning < 5) ? minScore + 8 : minScore;   // 16점(LI 약 5.5)
  // 수비 모드: 이미 상대 중인 타자(볼카운트가 0-0이 아님)에게는 투구수가 많아도 교체를 띄우지 않고, 새 타자가 타석에 들어온 뒤(0-0)부터 검토
  const facingBatter = mode === "defense" && (count.balls > 0 || count.strikes > 0);
  // 이닝 초/말이 바뀐 직후엔 공격/수비 모드(mode)가 한 박자 늦게 따라오므로, 그 사이에는 이전 모드 기준 추천(예: 우리 공격으로 넘어간 12회말에 우리 투수 교체 검토)이 잘못 뜨지 않게 막음
  const modeConsistent = !(sit.park && myTeam) || modeMatchesHalf(mode, sit.half, weAreHome);
  const worthIgnoringCount = modeConsistent && current && best && (closerForce || (sit.inning >= minInning && selOf(current) != null && selOf(best) != null &&
    (lv.score >= effectiveMinScore || distressBypass) &&
    (mode === "offense" ? (selOf(best) - selOf(current)) > marginThreshold : (selOf(current) - selOf(best)) > marginThreshold)));
  const worth = !facingBatter && worthIgnoringCount;
  const heldMidAtBat = facingBatter && worthIgnoringCount;   // 카운트만 아니었다면 교체를 검토했을 상황 (카드에 이유를 안내)

  // 리플레이 비교용: 앱이 교체 검토(worth)를 띄운 구간을 기록. 같은 선수에 대해 계속 검토 중이면 한 구간으로 묶음
  useEffect(() => {
    if (!liveOn || !liveCtx) return;
    const sig = lastLiveSigRef.current;
    if (sig == null) return;
    const kind = mode === "offense" ? "pinch" : "pitch";
    const flagged = !!(worth && best && current);
    const key = flagged ? `${kind}:${current.id}` : null;
    setReviewLog(l => {
      let out = l.map(e => ((e.kind === "pinch" || e.kind === "pitch") && e.open && e.key !== key ? { ...e, open: false } : e));
      let changed = out.some((e, i) => e !== l[i]);
      if (flagged) {
        const bestName = best.name.split(",")[0];
        const i = out.findIndex(e => e.open && e.key === key);
        if (i >= 0) {
          const e = out[i];
          if (e.lastSig !== sig || e.bestName !== bestName || e.lastInning !== sit.inning || e.lastHalf !== sit.half) {
            out = out.slice(); out[i] = { ...e, lastSig: sig, bestName, lastInning: sit.inning, lastHalf: sit.half }; changed = true;
          }
        } else {
          out = openOrReuse(out, { kind, key, curName: current.name.split(",")[0], bestName, inning: sit.inning, half: sit.half, outs: sit.outs, pa: sit.halfPA ?? null, lastInning: sit.inning, lastHalf: sit.half, startSig: sig, lastSig: sig, open: true, batterId: lastLiveRef.current?.batterId ?? null, paDone: lastLiveRef.current?.plays?.length ?? null });
          changed = true;
        }
      }
      return changed ? out : l;
    });
  }, [liveOn, worth, current?.id, best?.id, mode, sit.inning, sit.half, sit.outs, count.balls, count.strikes]);
  // 대주자·대수비 검토 구간 기록 (투수·대타와 같은 방식: 같은 항목을 계속 검토 중이면 한 구간으로 묶음)
  useEffect(() => {
    if (!liveOn || !liveCtx) return;
    const sig = lastLiveSigRef.current;
    if (sig == null) return;
    const flags = modeConsistent ? stratFlags : [];   // 이닝 초/말 전환 직후 모드가 늦게 따라오는 사이에는 기록하지 않음
    const keys = new Set(flags.map(f => f.key));
    setReviewLog(l => {
      let out = l.map(e => ((e.kind === "run" || e.kind === "field") && e.open && !keys.has(e.key) ? { ...e, open: false } : e));
      let changed = out.some((e, i) => e !== l[i]);
      for (const f of flags) {
        const i = out.findIndex(e => e.open && e.key === f.key);
        if (i >= 0) {
          const e = out[i];
          if (e.lastSig !== sig || e.bestName !== f.bestName || e.lastInning !== sit.inning || e.lastHalf !== sit.half) {
            out = out.slice(); out[i] = { ...e, lastSig: sig, bestName: f.bestName, lastInning: sit.inning, lastHalf: sit.half }; changed = true;
          }
        } else {
          out = openOrReuse(out, { kind: f.kind, key: f.key, label: f.label, curName: f.curName, bestName: f.bestName, inning: sit.inning, half: sit.half, outs: sit.outs, lastInning: sit.inning, lastHalf: sit.half, startSig: sig, lastSig: sig, open: true, batterId: lastLiveRef.current?.batterId ?? null, paDone: lastLiveRef.current?.plays?.length ?? null });
          changed = true;
        }
      }
      return changed ? out : l;
    });
  }, [liveOn, stratFlags, modeConsistent, sit.inning, sit.half, sit.outs, count.balls, count.strikes]);

  const chartData = rows.filter(r => r.proj != null).map(r => ({ id: r.id, name: r.name.split(",")[0] + (r.isCurrent ? "(현재)" : ""), value: r.proj }));

  const consecAuto = consecMode === "auto" && !!liveCtx?.date;
  const bullpenKey = myBullpen.filter(c => !c.isStarter).map(c => c.player.id).join(",");
  useEffect(() => {
    if (!consecAuto) { setConsecInfo(""); return undefined; }
    let stop = false;
    const list = myBullpen.filter(c => !c.isStarter);
    if (!list.length) return undefined;
    setConsecInfo("불러오는 중…");
    (async () => {
      const got = {}; let fail = 0;
      await Promise.all(list.map(async c => {
        try {
          const dates = await fetchPitcherLogDates(rawId(c.player), liveCtx.season);
          const n = consecBefore(dates, liveCtx.date);
          if (n != null) got[c.player.id] = Math.min(MAX_CONSEC, n); else fail++;
        } catch { fail++; }
      }));
      if (stop) return;
      setMyBullpen(bp => bp.map(c => (got[c.player.id] != null ? { ...c, consec: got[c.player.id] } : c)));
      setConsecInfo(fail ? `${fail}명은 불러오지 못해 입력값 유지` : "");
    })();
    return () => { stop = true; };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [consecAuto, bullpenKey, liveCtx?.date, liveCtx?.season]);
  const setConsec = (id, n) => setMyBullpen(bp => bp.map(c => c.player.id === id ? { ...c, consec: Math.max(0, Math.min(MAX_CONSEC, n)) } : c));

  return (
    <div className="app-root" style={{ maxWidth: 1080, margin: "0 auto" }}>
      <style>{tokens}</style>
      {myTeam && oppTeam && (() => {
        // 공격/수비를 색으로 구분 (공격 파랑·수비 주황). 화면 맨 위에 고정돼 스크롤해도 보임. 이닝 초/말 전환 직후 mode 가 늦게 따라오는 동안(modeConsistent=false)에는 중립 회색
        const t = !modeConsistent ? { c: "#868E96", label: "이닝 전환 중" }
          : mode === "offense" ? { c: "#1F5FD6", label: `공격 · ${myTeam} 타석` }
          : { c: "#E8590C", label: `수비 · ${oppTeam} 타석` };
        return (
          <>
            <div style={{ height: MODE_BAR_H }} />
            <div style={{ position: "fixed", top: 0, left: "50%", transform: "translateX(-50%)", width: "min(1080px, 100%)", height: MODE_BAR_H, borderRadius: "0 0 12px 12px", zIndex: 1100, background: t.c, color: "#fff", display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12.5, fontWeight: 700, letterSpacing: "0.02em", boxShadow: "0 1px 4px rgba(0,0,0,0.18)" }}>
              {t.label}
            </div>
          </>
        );
      })()}
      <div className="scoreboard">
        <div>
          <div className="brand">
            <span className="brand-mark" />
            <span className="brand-name">DUGOUT CALL</span>
          </div>
        </div>
        {myTeam && oppTeam && (
          <div className="state" aria-label="현재 경기 상황">
            <div className="cell"><div className="k">이닝</div><div className="v">{sit.inning}{sit.half === "bottom" ? "말" : "초"}</div></div>
            <div className="cell"><div className="k">우리</div><div className="v">{sit.scoreUs}</div></div>
            <div className="cell"><div className="k">상대</div><div className="v">{sit.scoreThem}</div></div>
            <div className="cell"><div className="k">아웃</div><div className="lamps">{[0, 1, 2].map(i => <span key={i} className={"lamp" + (i < sit.outs ? " on" : "")} />)}</div></div>
          </div>
        )}
      </div>

      <div style={{ padding: 20, display: "flex", flexDirection: "column", gap: 16 }}>
        <GameLoader onApply={applyGame} liveCtx={liveCtx} onLive={applyLive} setLiveOn={setLiveOn} onReplayState={handleReplayState} onToggleReview={() => setReviewOpen(v => !v)} />
        {liveCtx && replayInfo.replay && reviewOpen && (
          <ReplayReview winProb={winProb.pk === liveCtx?.pk ? winProb.map : null} mySide={liveCtx?.mySide} plays={Array.from(playsSeenRef.current.values()).sort((a, b) => a.idx - b.idx)} episodes={reviewLog} actualSubs={subHistory.filter(e => e.team === myTeam && e.type === "교체(라이브)")} visited={replayInfo.visited} total={replayInfo.total} onClose={() => setReviewOpen(false)} />
        )}
        <div className="card" style={{ padding: 6, display: "flex", gap: 6 }}>
          {(myTeam && oppTeam ? [["setup", "경기 설정"], ["play", "경기 진행"], ["sub", "교체 판단"], ["savant", "선수 서번트"], ["motion", "3D 모션 분석"]] : [["setup", "경기 설정"], ["savant", "선수 서번트"], ["motion", "3D 모션 분석"]]).map(([k, label]) => (
            <button key={k} onClick={() => setTab(k)} className="tab-btn"
              style={{
                flex: 1, position: "relative", padding: "10px 0", borderRadius: 8, fontSize: 13, fontWeight: effTab === k ? 700 : 500,
                border: "1px solid " + (effTab === k ? "var(--accent)" : "#D1D6DB"),
                background: effTab === k ? "var(--accent-bg)" : "transparent", color: effTab === k ? "var(--accent)" : "var(--text-dim)"
              }}>{label}{k === "sub" && worth && best && effTab !== "sub" && <span style={{ position: "absolute", top: 7, right: 10, width: 7, height: 7, borderRadius: 4, background: "var(--bad)" }} />}</button>
          ))}
        </div>
        {effTab === "motion" && (
          <MotionAnalysisTab currentBatter={currentBatter} unknownBatter={unknownBatter} currentPitcher={currentPitcher} unknownOnMound={unknownOnMound} />
        )}
        {effTab === "savant" && (
          <SavantTab currentBatter={currentBatter} unknownBatter={unknownBatter} currentPitcher={currentPitcher} unknownOnMound={unknownOnMound}
            selBat={savantBat} setSelBat={setSavantBat} selPit={savantPit} setSelPit={setSavantPit} defaultSeason={liveCtx?.season || new Date().getFullYear()} />
        )}
        <div style={{ ...tabShow("setup"), flexDirection: "column", gap: 16, ...(effTab === "setup" ? { display: "flex" } : {}) }}>
        <div className="card" style={{ padding: 16, display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <div>
            <label style={{ fontSize: 11, color: "var(--text-faint)", display: "block", marginBottom: 4 }}>우리 팀</label>
            <TeamSelect value={myTeam} onChange={setMyTeam} placeholder="우리 팀 선택" />
          </div>
          <div>
            <label style={{ fontSize: 11, color: "var(--text-faint)", display: "block", marginBottom: 4 }}>상대 팀</label>
            <TeamSelect value={oppTeam} onChange={setOppTeam} placeholder="상대 팀 선택" />
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
          <LineupBuilder title="우리 팀 라인업" team={myTeam} order={myOrder} setOrder={setMyOrder} showRoster
            bench={myBench} setBench={setMyBench} starter={myStarter} setStarter={setMyStarter} bullpen={myBullpen} setBullpen={setMyBullpen}
            oppStarter={oppStarter} history={subHistory} removedIds={myRemoved} onReset={resetMyLineup} benchUnknown={unknownRoster.mine.bench} bullpenUnknown={unknownRoster.mine.pen} />
          <LineupBuilder title="상대 팀 라인업" team={oppTeam} order={oppOrder} setOrder={setOppOrder} showRoster
            bench={oppBench} setBench={setOppBench} starter={oppStarter} setStarter={setOppStarter} bullpen={oppBullpen} setBullpen={setOppBullpen}
            oppStarter={myStarter} history={subHistory} removedIds={oppRemoved} onReset={resetOppLineup} benchUnknown={unknownRoster.opp.bench} bullpenUnknown={unknownRoster.opp.pen} />
        </div>
        </div>

        {myTeam && oppTeam && (
          <>
            <div className="card" style={{ padding: 6, gap: 6, ...(inGame ? { display: "flex" } : { display: "none" }) }}>
              {[["offense", "우리 팀 공격", Swords], ["defense", "우리 팀 수비", Shield]].map(([k, label, Icon]) => (
                <button key={k} onClick={() => setMode(k)} className="tab-btn"
                  style={{
                    flex: 1, display: "flex", alignItems: "center", justifyContent: "center", gap: 6, padding: "10px 0", borderRadius: 8, fontSize: 13,
                    border: "1px solid " + (mode === k ? "var(--accent)" : "#D1D6DB"),
                    background: mode === k ? "var(--accent-bg)" : "transparent", color: mode === k ? "var(--accent)" : "var(--text-dim)"
                  }}><Icon size={14} />{label}</button>
              ))}
            </div>

            <div style={{ display: inGame ? "grid" : "none", gridTemplateColumns: "260px minmax(0, 1fr)", gap: 16 }}>
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <GameSituationBar sit={sit} setSit={setSit} myTeam={myTeam} oppTeam={oppTeam} onThirdOut={onThirdOut} />
                <LeverageMeter sit={sit} mode={mode} atBatBatter={currentBatter} leagueAvg={leagueAvg} batterSlot={mode === "defense" ? oppBatterIdx + 1 : myBatterIdx + 1} />
                <FieldDisplay sit={sit} setSit={setSit} battingTeam={battingTeam} battingOrder={battingOrder} fielding={fielding} currentPitcher={currentPitcher} currentBatter={currentBatter}
                  mode={mode} fieldingOrder={fieldingOrder} fieldingBench={fieldingBenchResolved} battingBench={battingBenchResolved}
                  onDefenseSub={fieldingDefenseSub} onReposition={fieldingReposition} onPinchRun={battingPinchRun} onSwapPositions={fieldingSwap} onPickoff={confirmPickoff} onBalk={confirmBalk} />
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                  <span className="headline" style={{ fontSize: 14, color: "var(--text-dim)" }}>
                    {mode === "offense" ? `${myTeam} 타순` : `${oppTeam} 타순`}
                  </span>
                  <select
                    value={mode === "offense" ? myBatterIdx : oppBatterIdx}
                    onChange={e => (mode === "offense" ? setMyBatterIdx : setOppBatterIdx)(Number(e.target.value))}
                    style={{ minWidth: 160 }}>
                    {(mode === "offense" ? myOrder : oppOrder).map((slot, i) => (
                      <option key={i} value={i}>{i + 1}번 {slot.pos ? `(${slot.pos}) ` : ""}{slot.player ? slot.player.name : "미지정"}</option>
                    ))}
                  </select>
                </div>
                <div style={{ ...tabShow("play"), flexDirection: "column", gap: 14, ...(effTab === "play" ? { display: "flex" } : {}) }}>
                <MatchupPanel season={liveCtx?.season || new Date().getFullYear()} mode={mode} currentBatter={currentBatter} currentPitcher={currentPitcher} unknownBatter={unknownBatter} unknownPitcher={unknownOnMound} projX={current?.proj ?? null} leagueAvg={leagueAvg} effectiveSit={effectiveSit}
                  currentLineupSlot={currentBatter ? (mode === "offense" ? myBatterIdx : oppBatterIdx) + 1 : null} />
                <PitchAdvicePanel mode={mode} batter={currentBatter} pitcher={currentPitcher} unknownBatter={unknownBatter} unknownPitcher={unknownOnMound} count={count} setCount={setCount} sit={sit} umpId={umpId} setUmpId={setUmpId} todayMix={todayMix} />
                <NextBatterPreview pv={nextPreview} />
                <TodayLogPanel player={logBatter} todayLog={todayLog} setTodayLog={setTodayLog} role={mode === "offense" ? "우리 타자" : "상대 타자"}
                  onConfirmPlay={confirmPlayOutcome} pendingOutcome={pendingOutcome} onStageOutcome={stagePendingOutcome}
                  pendingFates={pendingFates} setPendingFates={setPendingFates} sit={sit} boxScore={boxScore} onSteal={confirmSteal}
                  onAdvance={advancePlay} onUndo={undoPlay} canUndo={playHistoryStack.length > 0}
                  currentPitcher={currentPitcher} pitchCountLog={pitchCountLog} pendingPitchCount={pendingPitchCount} setPendingPitchCount={setPendingPitchCount} />
                </div>
                {(() => {
                  const recs = [];
                  if (worth && best && current) recs.push({ title: mode === "offense" ? "대타" : "투수 교체", text: `${current.name} → ${best.name}`, label: "확정", kind: "sub" });
                  recs.push(...stratRecs);
                  if (!recs.length) return null;
                  const doRec = (r) => {
                    if (r.kind === "sub") { if (best) (mode === "offense" ? confirmBatterSub : confirmPitcherSub)(best); }
                    else if (r.kind === "pinch") { const pl = myBench.find(x => x.id === r.id); if (pl) confirmPinchRun(r.base, pl); }
                    else if (r.kind === "def") { const pl = myBench.find(x => x.id === r.id); if (pl) confirmDefenseSub(r.pos, pl); }
                  };
                  return (
                    <div style={{ position: "fixed", right: 14, bottom: 14, zIndex: 999, width: 340, maxWidth: "calc(100vw - 28px)", background: "#FFFFFF", border: "1px solid var(--accent-border)", borderLeft: "4px solid var(--accent)", borderRadius: 10, boxShadow: "0 4px 16px rgba(0,0,0,0.16)" }}>
                      <button onClick={() => { setDockOpen(v => !v); if (!dockOpen) setTab("sub"); }} className="tab-btn" style={{ display: "flex", width: "100%", alignItems: "center", gap: 6, padding: "8px 12px", background: "none", border: "none", cursor: "pointer", fontSize: 13, fontWeight: 700, color: "var(--accent)" }}>
                        <RefreshCw size={14} /> {recs.some(r => !r.alert && !r.consider) ? `교체 추천 ${recs.filter(r => !r.alert && !r.consider).length}건${recs.some(r => r.consider) ? ` · 고려 ${recs.filter(r => r.consider).length}건` : ""}` : recs.some(r => r.consider) ? `교체 고려 ${recs.filter(r => r.consider).length}건` : "라인업 경고"} <span style={{ marginLeft: "auto", color: "var(--text-faint)", fontSize: 11 }}>{dockOpen ? "접기 ▼" : "펼치기 ▲"}</span>
                      </button>
                      {dockOpen && recs.map((r, i) => (
                        <div key={i} style={{ display: "flex", alignItems: "center", gap: 8, padding: "6px 12px", borderTop: "1px solid #F1F3F5", fontSize: 13 }}>
                          {!r.alert && <span style={{ color: "var(--text-faint)", fontSize: 11, minWidth: 44 }}>{r.title}</span>}
                          <b style={{ flex: 1, color: r.alert ? "var(--bad)" : r.consider ? "var(--text-dim)" : "var(--text)", fontWeight: r.consider ? 500 : 700 }}>{r.text}</b>
                          {!r.alert && !r.consider && <button onClick={() => doRec(r)} className="tab-btn" style={{ fontSize: 11, padding: "3px 9px", borderRadius: 6, border: "1px solid var(--accent-border)", background: "var(--accent-bg)", color: "var(--accent)", cursor: "pointer" }}>{r.label}</button>}
                        </div>
                      ))}
                    </div>
                  );
                })()}
                <div style={{ ...tabShow("sub"), flexDirection: "column", gap: 14, ...(effTab === "sub" ? { display: "flex" } : {}) }}>
                {mode === "defense" && (
                  <PitcherChangeBar bullpen={myBullpen.filter(c => !myRemoved.has(c.player.id) && c.player.id !== currentMyPitcher?.id)} onChangePitcher={confirmPitcherSub} label="투수 교체" />
                )}
                {battingBenchResolved.length > 0 && (
                  <PinchHitBar myBench={battingBenchResolved} onPinchHit={battingBatterSub} label={mode === "offense" ? "대타 기용" : "상대 대타 기록"} />
                )}
                {mode === "offense" && oppBullpen.length > 0 && (
                  <PitcherChangeBar bullpen={oppBullpen} onChangePitcher={oppConfirmPitcherSub} label="상대 투수 교체 기록" />
                )}
                <RecommendationCard mode={mode} sit={sit} current={current} best={best} worth={worth} leagueAvg={leagueAvg}
                  currentBatter={currentBatter} currentPitcher={currentPitcher} pcGuide={pcGuide} lv={lv} minScore={minScore} minInning={minInning} marginThreshold={marginThreshold} effectiveMinScore={effectiveMinScore}
                  todayBad={todayBad} fadingTtop={fadingTtop} newInningPull={newInningPull} heldCount={heldMidAtBat ? count : null} closerForce={closerForce} />
                <StrategyPanel mode={mode} sit={sit} myBench={myBench} fielding={fielding} currentPitcher={currentPitcher} currentBatter={currentBatter} lv={lv} onPinchRun={confirmPinchRun} onDefenseSub={confirmDefenseSub} onRecs={setStratRecs} onFlags={onStratFlags} />
                {rows.length > 0 && (
                  <div className="card" style={{ padding: 16 }}>
                    <div style={{ fontSize: 12, color: "var(--text-faint)", marginBottom: 10 }}>
                      {mode === "offense" ? "타자별 예상 xwOBA (높을수록 유리)" : "투수별 예상 허용 xwOBA (낮을수록 유리)"}
                    </div>
                    <MiniBarChart data={chartData} highlightId={best?.id} />
                  </div>
                )}
                {rows.length > 0 && (
                  <CandidateTable mode={mode} rows={rows} best={best}
                    next3Names={mode === "defense" && isInningStart(sit) ? [0, 1, 2].map(k => oppOrder[(oppBatterIdx + k) % 9]?.player).filter(Boolean).map(pl => pl.name.split(",")[0]) : null}
                    currentId={mode === "defense" ? currentPitcherId : null}
                    setCurrentId={(id) => {
                      if (mode !== "defense") return;
                      const activeId = currentPitcherId || myStarter?.id;
                      if (id === activeId) return;
                      const newPitcher = rows.find(r => r.id === id);
                      if (newPitcher) confirmPitcherSub(newPitcher);
                    }} setConsec={consecAuto ? null : setConsec} consecUi={liveCtx?.date ? { auto: consecAuto, info: consecInfo, onChange: setConsecMode } : null} />
                )}
                {mode === "offense" && myBench.length === 0 && (
                  <div className="card" style={{ padding: 16, fontSize: 12, color: "var(--text-faint)", textAlign: "center" }}>
                    왼쪽 위 "우리 팀 라인업"에서 벤치 선수를 추가하면 대타 후보 비교가 표시됩니다.
                  </div>
                )}
                {mode === "defense" && myBullpen.length === 0 && (
                  <div className="card" style={{ padding: 16, fontSize: 12, color: "var(--text-faint)", textAlign: "center" }}>
                    왼쪽 위 "우리 팀 라인업"에서 불펜 투수를 추가하면 교체 후보 비교가 표시됩니다. 연투 일수는 후보표에서 입력합니다.
                  </div>
                )}
                </div>
              </div>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
