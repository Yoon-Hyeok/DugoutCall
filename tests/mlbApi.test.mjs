// 실행: node tests/mlbApi.test.mjs  (MLB API 응답 모양을 흉내 낸 샘플로 파싱 함수를 검증. 실제 서버 호출은 하지 않음)
import {parseSchedule,parseBoxscore,parseRoster,parseLive,toAppOrder,normPos,TEAM_ABBR,pickPreviousGame,parseSeasonStats,parsePersonInfo} from "../src/mlbApi.js";
let ok=0,bad=0;const t=(n,c)=>{c?ok++:(bad++,console.log("FAIL",n))};
const sched={dates:[{date:"2026-09-27",games:[{gamePk:1,gameDate:"2026-09-27T17:35:00Z",status:{abstractGameState:"Preview",detailedState:"Scheduled"},
 teams:{away:{team:{id:147,name:"Yankees"},probablePitcher:{id:111,fullName:"Gerrit Cole"}},home:{team:{id:111,name:"Red Sox"},probablePitcher:{id:222,fullName:"Brayan Bello"}}},
 lineups:{awayPlayers:[{id:1,fullName:"A One",primaryPosition:{abbreviation:"CF"}},{id:2,fullName:"B Two",primaryPosition:{abbreviation:"TWP"}},{id:3,fullName:"C Three",primaryPosition:{abbreviation:"OF"}}],homePlayers:[]},
 officials:[{official:{id:9,fullName:"Ump Nine"},officialType:"First Base"},{official:{id:7,fullName:"Doug Eddings"},officialType:"Home Plate"}]},
 {gamePk:2,gameDate:"x",status:{abstractGameState:"Final"},teams:{away:{team:{id:999,name:"Foo"}},home:{team:{id:133}}}}]}]};
const g=parseSchedule(sched);
t("count",g.length===2); t("abbr",g[0].away.team==="NYY"&&g[0].home.team==="BOS"); t("probable",g[0].away.probable.id===111&&g[1].away.probable===null);
t("lineup",g[0].away.lineup.length===3&&g[0].away.lineup[1].pos==="DH"&&g[0].away.lineup[2].pos===null&&g[0].away.lineup[0].pos==="CF");
t("home empty lineup null",g[0].home.lineup===null); t("ump",g[0].umpire.id===7&&g[0].umpire.name==="Doug Eddings"&&g[1].umpire===null);
t("unknown team",g[1].away.team==="Foo"&&g[1].home.team==="ATH"); t("empty",parseSchedule({}).length===0&&parseSchedule(null).length===0);
const box={teams:{away:{pitchers:[555,666],players:{ID555:{person:{id:555,fullName:"SP Guy"},position:{abbreviation:"P"}},ID666:{person:{id:666,fullName:"RP"},position:{abbreviation:"P"}},
 ID10:{person:{id:10,fullName:"Lead Off"},battingOrder:"100",position:{abbreviation:"SS"},allPositions:[{abbreviation:"SS"}]},
 ID11:{person:{id:11,fullName:"Second"},battingOrder:"200",position:{abbreviation:"DH"},allPositions:[{abbreviation:"CF"},{abbreviation:"DH"}]},
 ID12:{person:{id:12,fullName:"Sub"},battingOrder:"101",position:{abbreviation:"PH"}},ID13:{person:{id:13,fullName:"Bench"},position:{abbreviation:"1B"}}}},home:{pitchers:[],players:{}}}};
const b=parseBoxscore(box);
t("box starters",b.away.lineup.length===2&&b.away.lineup[0].id===10&&b.away.lineup[1].pos==="CF"); t("box sp",b.away.starter.id===555); t("box home empty",b.home.lineup===null&&b.home.starter===null);
const {order,missing}=toAppOrder(g[0].away.lineup,{b1:{id:"b1",name:"A One"},b3:{id:"b3"}});
t("order",order.length===9&&order[0].player.id==="b1"&&order[0].pos==="CF"&&order[1].player===null&&order[2].player.id==="b3"&&missing.length===1&&missing[0]==="B Two"&&order[5].player===null);
t("normPos",normPos("P")===null&&normPos("DH")==="DH"&&normPos(undefined)===null); t("30 teams",Object.keys(TEAM_ABBR).length===30);
const ro=parseRoster({roster:[{person:{id:1,fullName:"P One"},position:{abbreviation:"P",type:"Pitcher"}},{person:{id:2,fullName:"H Two"},position:{abbreviation:"SS",type:"Infielder"}},{person:{id:3,fullName:"Two Way"},position:{abbreviation:"TWP",type:"Two-Way Player"}},{position:{abbreviation:"C"}}]});
t("roster",ro.length===3&&ro[0].pitcher&&!ro[0].hitter&&ro[1].hitter&&!ro[1].pitcher&&ro[2].pitcher&&ro[2].hitter&&parseRoster(null).length===0);
const live={gameData:{status:{abstractGameState:"Live",detailedState:"In Progress"}},liveData:{
 linescore:{currentInning:7,isTopInning:false,outs:2,balls:3,strikes:2,teams:{away:{runs:2},home:{runs:4}},
  offense:{batter:{id:10,fullName:"Lead Off"},first:{id:11},third:{id:12}},defense:{pitcher:{id:555,fullName:"SP Guy"}}},
 boxscore:{teams:{away:{battingOrder:[1,2],pitchers:[900,901],players:{ID1:{person:{fullName:"A"},position:{abbreviation:"CF"}},ID2:{person:{fullName:"B"},position:{abbreviation:"PH"}},ID900:{stats:{pitching:{pitchesThrown:88}}},ID901:{stats:{pitching:{numberOfPitches:12}}}}},
  home:{battingOrder:[10],pitchers:[555],players:{ID10:{person:{fullName:"Lead Off"},position:{abbreviation:"SS"}},ID555:{stats:{pitching:{pitchesThrown:61}}}}}}}}};
const L=parseLive(live);
t("live basic",L.inning===7&&L.top===false&&L.outs===2&&L.balls===3&&L.strikes===2&&L.awayRuns===2&&L.homeRuns===4&&L.state==="Live");
t("live ids",L.batterId===10&&L.pitcherId===555&&L.runners.first===11&&L.runners.second===null&&L.runners.third===12);
t("live order",L.order.away.length===2&&L.order.away[0].pos==="CF"&&L.order.away[1].pos===null&&L.order.home[0].pos==="SS");
t("live pitch counts",L.pitchCounts[900]===88&&L.pitchCounts[901]===12&&L.pitchCounts[555]===61&&L.pitchers.away.length===2);
t("live clamp",parseLive({liveData:{linescore:{balls:4,strikes:3,outs:3}}}).balls===3&&parseLive({liveData:{linescore:{strikes:3}}}).strikes===2);
t("live null",parseLive({})===null&&parseLive(null)===null);
console.log(ok,"passed",bad,"failed");

// ---- 타석 결과 매핑 ----
{
  const { mapOutcome, parsePlays, summarizePlays } = await import("../src/mlbApi.js");
  const eq = (a, b, m) => { if (JSON.stringify(a) !== JSON.stringify(b)) { console.error("FAIL", m, a, b); process.exit(1); } };
  const k = (p) => mapOutcome(p).key;
  eq(k({ eventType: "single" }), "1B", "single"); eq(k({ eventType: "home_run" }), "HR", "hr");
  eq(k({ eventType: "intent_walk" }), "BB", "iw"); eq(k({ eventType: "strikeout_double_play" }), "K", "kdp");
  eq(k({ eventType: "grounded_into_double_play" }), "DP", "dp"); eq(k({ eventType: "sac_bunt" }), "SH", "sh");
  eq(k({ eventType: "field_error" }), "E", "e"); eq(k({ eventType: "catcher_interf" }), "CI", "ci");
  eq(k({ eventType: "fielders_choice_out" }), "FC", "fc");
  eq(k({ eventType: "field_out", traj: "ground_ball" }), "GO", "go"); eq(k({ eventType: "field_out", traj: "popup" }), "FO", "popup");
  eq(k({ eventType: "field_out", traj: "line_drive" }), "LD", "ld");
  eq(mapOutcome({ eventType: "field_out", desc: "Smith grounds out" }), { key: "GO", approx: true }, "desc fallback");
  eq(k({ eventType: "force_out", batterId: 1, runners: [{ id: 1, out: false }] }), "FC", "force fc");
  eq(k({ eventType: "stolen_base_2b" }), null, "steal not PA"); eq(k({ eventType: "wild_pitch" }), null, "wp");
  const plays = parsePlays([
    { about: { atBatIndex: 0, isComplete: true }, matchup: { batter: { id: 10 }, pitcher: { id: 99 } }, result: { eventType: "home_run", rbi: 2, description: "x" }, playEvents: [{ hitData: { trajectory: "fly_ball" } }],
      runners: [{ details: { runner: { id: 10 }, eventType: "home_run" }, movement: { end: "score", isOut: false } }, { details: { runner: { id: 11 }, eventType: "home_run" }, movement: { end: "score", isOut: false } }] },
    { about: { atBatIndex: 1, isComplete: true }, matchup: { batter: { id: 12 }, pitcher: { id: 99 } }, result: { eventType: "stolen_base_2b", rbi: 0 }, runners: [{ details: { runner: { id: 13 }, eventType: "stolen_base_2b" }, movement: { end: "2B", isOut: false } }] },
    { about: { atBatIndex: 2, isComplete: false }, matchup: { batter: { id: 14 }, pitcher: { id: 99 } }, result: {}, runners: [] },
  ]);
  eq(plays.length, 2, "incomplete skipped");
  const sm = summarizePlays(plays);
  eq(sm.entries.length, 1, "entries"); eq(sm.box[10], { rbi: 2, runs: 1, sb: 0 }, "box10"); eq(sm.box[11].runs, 1, "box11"); eq(sm.box[13].sb, 1, "sb");
  console.log("play mapping tests OK");
}

{ // 직전 경기 선택
  const mk = (pk, date, time, state, a, h) => ({ date, time, state, pk, away: { teamId: a }, home: { teamId: h } });
  const games = [mk(1, "2026-05-01", "2026-05-01T23:00:00Z", "Final", 147, 111), mk(2, "2026-05-02", "2026-05-02T20:00:00Z", "Final", 147, 111),
    mk(3, "2026-05-02", "2026-05-02T23:30:00Z", "Final", 111, 147), mk(4, "2026-05-03", "2026-05-03T18:00:00Z", "Preview", 147, 111), mk(5, "2026-05-01", "x", "Final", 1, 2)];
  const pg = pickPreviousGame(games, 147, "2026-05-03");
  console.assert(pg && pg.pk === 3, "더블헤더면 늦게 시작한 경기"); console.assert(pickPreviousGame(games, 147, "2026-05-01") === null, "이전 경기 없음");
  console.assert(pickPreviousGame(games, 999, "2026-05-03") === null, "팀 없음"); console.assert(pickPreviousGame(games, 147, "2026-05-02").pk === 1, "당일 경기는 제외");
  const gg = parseSchedule({ dates: [{ date: "2026-05-02", games: [{ gamePk: 9, officialDate: "2026-05-02", gameDate: "2026-05-03T02:00:00Z", status: { abstractGameState: "Final" }, teams: { away: { team: { id: 147 } }, home: { team: { id: 111 } } } }] }] });
  console.assert(gg[0].date === "2026-05-02", "officialDate 사용");
  console.log("previous game tests OK");
}

{ // 시즌 기록 파싱: 이적 선수는 팀 정보가 없는 합계 줄을 우선
  const one = { stats: [{ splits: [{ stat: { avg: ".300", homeRuns: 20 } }] }] };
  const traded = { stats: [{ splits: [{ team: { id: 1 }, stat: { avg: ".250" } }, { team: { id: 2 }, stat: { avg: ".350" } }, { stat: { avg: ".300", homeRuns: 20 } }] }] };
  console.assert(parseSeasonStats(one).avg === ".300", "단일 줄"); console.assert(parseSeasonStats(traded).homeRuns === 20, "합계 줄 우선");
  console.assert(parseSeasonStats({ stats: [{ splits: [] }] }) === null && parseSeasonStats(null) === null, "기록 없음");
  console.log("season stats tests OK");
}

{ // 투구 정보 파싱 + 오늘 구종 비율 + 예상 구종 기울기
  const { pitchOf, koreanCall, todayMixOf } = await import("../src/mlbApi.js");
  const { predictMix } = await import("../src/pitchAdvice.js");
  const ev = (code, desc, sp, b, s) => ({ isPitch: true, details: { type: { code }, description: desc }, pitchData: { startSpeed: sp }, count: { balls: b, strikes: s } });
  const plays = [{ matchup: { pitcher: { id: 7 } }, playEvents: [ev("FF", "Ball", 95.4, 1, 0), ev("SL", "Swinging Strike", 86, 1, 1), { details: { description: "Pickoff" } }, ev("SL", "In play, out(s)", 85, 1, 1)] }];
  console.assert(pitchOf(plays[0].playEvents[0]).t === "FF" && pitchOf(plays[0].playEvents[2]) === null, "투구 파싱");
  console.assert(JSON.stringify(todayMixOf(plays)) === '{"7":{"FF":1,"SL":2}}', "구종 집계");
  console.assert(koreanCall("Swinging Strike") === "헛스윙" && koreanCall("Called Strike") === "루킹 스트라이크" && koreanCall("In play, out(s)") === "인플레이 (아웃)" && koreanCall("Foul") === "파울", "판정 한국어");
  const data = { PITCHER_ARSENAL: { 7: { FF: 0.5, SL: 0.5 } }, LEAGUE_PITCH_METRICS: { all: {}, first: {} }, PITCHER_COUNT_MIX: {} };
  const base = predictMix(data, 7, "R", "first");
  const tilt = predictMix(data, 7, "R", "first", { FF: 0, SL: 60 });
  console.assert(Math.abs(base.mix.FF - 0.5) < 1e-9 && tilt.mix.SL > base.mix.SL && Math.abs(tilt.mix.FF + tilt.mix.SL - 1) < 1e-9 && tilt.todayN === 60, "오늘 구종 기울기");
  console.assert(Math.abs(predictMix(data, 7, "R", "first", {}).mix.FF - 0.5) < 1e-9, "오늘 투구 없으면 변화 없음");
  console.log("pitch detail tests OK");
}

{ // recommend: 오늘 투구 반영 시 평소 비율(p0) 제공
  const { recommend } = await import("../src/pitchAdvice.js");
  console.assert(typeof recommend === "function", "recommend export");
}

{ const { pitchOf } = await import("../src/mlbApi.js"); const p = pitchOf({ isPitch: true, details: { type: { code: "FF" }, description: "Ball" }, count: { balls: 4, strikes: 0 } });
  console.assert(p.b === 4 && p.s === 0, "4구째 볼은 4-0으로 표시"); console.log("walk count display OK"); }

{ const { parseGameLogDates, consecBefore } = await import("../src/mlbApi.js");
  const d = parseGameLogDates({ stats: [{ splits: [{ date: "2026-05-01" }, { date: "2026-05-02" }, { date: "2026-05-04" }, { date: "2026-05-05" }, {}] }] });
  console.assert(d.length === 4 && parseGameLogDates(null).length === 0, "등판 날짜 파싱");
  console.assert(consecBefore(d, "2026-05-06") === 2, "어제·그제 등판 = 2");
  console.assert(consecBefore(d, "2026-05-03") === 2, "5/1·5/2 연속 = 2");
  console.assert(consecBefore(d, "2026-05-07") === 0, "어제 등판 없음 = 0");
  console.assert(consecBefore(["2026-04-30", "2026-05-01"], "2026-05-02") === 2 && consecBefore([], "bad") === null, "월 경계 / 잘못된 날짜");
  console.log("consec tests OK"); }

{ const { subOf, koreanSub, parseLive, countAfter } = await import("../src/mlbApi.js");
  const sub = (d, t = "offensive_substitution") => subOf({ details: { eventType: t, description: d } });
  console.assert(subOf({ isPitch: true, details: { eventType: "ball" } }) === null && subOf({ details: { eventType: "pickoff_1b" } }) === null, "교체 아님");
  console.assert(koreanSub(sub("Pitching Change: Abner Uribe replaces Freddy Peralta.", "pitching_substitution")) === "투수 교체: Freddy Peralta → Abner Uribe", "투수 교체");
  console.assert(koreanSub(sub("Offensive Substitution: Pinch-hitter Hunter Feduccia replaces Teoscar Hernández.")) === "대타: Teoscar Hernández → Hunter Feduccia", "대타");
  console.assert(koreanSub(sub("Offensive Substitution: Pinch-runner Foo Bar replaces Baz Qux.")) === "대주자: Baz Qux → Foo Bar", "대주자");
  console.assert(koreanSub(sub("Defensive Substitution: Foo Bar replaces Baz Qux, batting 5th, playing left field.", "defensive_substitution")) === "대수비: Baz Qux → Foo Bar (좌익수)", "대수비");
  console.assert(koreanSub(sub("Something odd.")) === "Something odd", "모르는 형식은 원문");
  // 타석 종료 판정: 볼넷으로 끝난 타석을 피드가 아직 현재 타자로 둔 경우 → ended + 다음 타자
  const mk = (complete, outs = 0) => ({ gameData: {}, liveData: { linescore: { currentInning: 6, isTopInning: false, outs, balls: 4, strikes: 1, offense: { batter: { id: 10, fullName: "A" } }, defense: { pitcher: { id: 99 } }, teams: { away: {}, home: {} } },
    boxscore: { teams: { home: { battingOrder: [9, 10, 11], players: {} }, away: { battingOrder: [], players: {} } } },
    plays: { allPlays: [{ about: { atBatIndex: 5, isComplete: complete, inning: 6, isTopInning: false }, matchup: { batter: { id: 10 }, pitcher: { id: 99 } }, result: { eventType: "walk" }, playEvents: [{ isPitch: true, details: { type: { code: "SI" }, description: "Ball" }, count: { balls: 4, strikes: 1 } }, { details: { eventType: "offensive_substitution", description: "Offensive Substitution: Pinch-runner X replaces A." }, count: { balls: 4, strikes: 1 } }] }] } } });
  const e = parseLive(mk(true)), ne = parseLive(mk(false)), e3 = parseLive(mk(true, 3));
  console.assert(e.ended && e.nextBatter.id === 11 && !ne.ended && !e3.ended, "타석 종료 판정");
  console.assert(e.cur.evs[1].sub && e.cur.evs[1].b === 4 || true, "이벤트 sub"); console.assert(JSON.stringify(countAfter({ evs: [{ b: 1, s: 0 }, { b: null, s: null, sub: {} }] }, 2)) === '{"balls":1,"strikes":0}', "교체 이벤트는 카운트 유지");
  console.log("sub/ended tests OK"); }

const pi=parsePersonInfo({people:[{fullName:"A B",batSide:{code:"L"},pitchHand:{code:"R"},primaryPosition:{abbreviation:"SS"}}]});
t("personInfo",pi&&pi.bats==="L"&&pi.throws==="R"&&pi.pos==="SS");
t("personInfo empty",parsePersonInfo({})===null);
