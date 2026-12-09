// MLB 공식 Stats API(statsapi.mlb.com)에서 경기 일정·선발 예고·라인업·주심을 불러와 앱 형식으로 바꿉니다.
// 브라우저에서 직접 호출하며 별도 키는 필요 없습니다. 파싱 함수는 순수 함수라 따로 테스트할 수 있습니다.

const BASE = "https://statsapi.mlb.com/api/v1";
const LINEUP_POSITIONS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"];

// MLB 팀 id → 앱에서 쓰는 팀 약어 (Statcast 기준)
export const TEAM_ABBR = {
  108: "LAA", 109: "AZ", 110: "BAL", 111: "BOS", 112: "CHC", 113: "CIN", 114: "CLE", 115: "COL", 116: "DET", 117: "HOU",
  118: "KC", 119: "LAD", 120: "WSH", 121: "NYM", 133: "ATH", 134: "PIT", 135: "SD", 136: "SEA", 137: "SF", 138: "STL",
  139: "TB", 140: "TEX", 141: "TOR", 142: "MIN", 143: "PHI", 144: "ATL", 145: "CWS", 146: "MIA", 147: "NYY", 158: "MIL",
};

/** API 포지션 약어 → 앱 라인업 포지션 (모르는 값은 null → 사용자가 직접 지정) */
export function normPos(abbr) {
  if (!abbr) return null;
  if (abbr === "TWP") return "DH";
  return LINEUP_POSITIONS.includes(abbr) ? abbr : null;
}

const homePlateUmp = (g) => {
  const o = (g.officials || []).find((x) => x.officialType === "Home Plate");
  return o && o.official ? { id: o.official.id, name: o.official.fullName } : null;
};

const sideLineup = (players) =>
  Array.isArray(players) && players.length
    ? players.map((p) => ({ id: p.id, name: p.fullName, pos: normPos(p.primaryPosition?.abbreviation) }))
    : null;

/** 일정 응답 → [{pk, state, detail, time, home:{team,probable,lineup}, away:{...}, umpire}] */
export function parseSchedule(json) {
  const games = [];
  for (const d of json?.dates || []) {
    for (const g of d.games || []) {
      const side = (k, lk) => ({
        team: TEAM_ABBR[g.teams?.[k]?.team?.id] || g.teams?.[k]?.team?.abbreviation || g.teams?.[k]?.team?.name || "?",
        teamId: g.teams?.[k]?.team?.id,
        probable: g.teams?.[k]?.probablePitcher ? { id: g.teams[k].probablePitcher.id, name: g.teams[k].probablePitcher.fullName } : null,
        lineup: sideLineup(g.lineups?.[lk]),
      });
      games.push({
        pk: g.gamePk, date: g.officialDate || d.date || null, time: g.gameDate, state: g.status?.abstractGameState || "", detail: g.status?.detailedState || "",
        away: side("away", "awayPlayers"), home: side("home", "homePlayers"), umpire: homePlateUmp(g),
      });
    }
  }
  return games;
}

/** 팀 일정(parseSchedule 결과)에서 dateIso(그 경기 날짜) 이전에 끝난 가장 최근 경기 */
export function pickPreviousGame(games, teamId, dateIso) {
  const c = (games || []).filter((g) => g.state === "Final" && g.date && g.date < dateIso && (g.away.teamId === teamId || g.home.teamId === teamId));
  c.sort((a, b) => (a.date === b.date ? String(b.time).localeCompare(String(a.time)) : b.date.localeCompare(a.date)));
  return c[0] || null;
}

/** 박스스코어 응답 → 양 팀의 "선발 라인업"(타순 1~9, 선발 출전 포지션)과 선발 투수. 진행 중·종료된 경기용 */
export function parseBoxscore(json) {
  const out = {};
  for (const k of ["away", "home"]) {
    const t = json?.teams?.[k];
    if (!t) continue;
    const starters = Object.values(t.players || {})
      .filter((p) => p.battingOrder && String(p.battingOrder).endsWith("00"))
      .sort((a, b) => Number(a.battingOrder) - Number(b.battingOrder))
      .map((p) => ({ id: p.person.id, name: p.person.fullName, pos: normPos(p.allPositions?.[0]?.abbreviation || p.position?.abbreviation) }));
    const sp = (t.pitchers || [])[0];
    const sp0 = sp != null ? t.players?.["ID" + sp]?.person : null;
    out[k] = { lineup: starters.length ? starters : null, starter: sp0 ? { id: sp0.id, name: sp0.fullName } : null };
  }
  return out;
}

/** API 라인업 → 앱 order(9칸)와 데이터에 없는 선수 이름 목록 */
export function toAppOrder(lineup, battersById) {
  const order = Array.from({ length: 9 }, () => ({ pos: null, player: null }));
  const missing = [];
  (lineup || []).slice(0, 9).forEach((p, i) => {
    const player = battersById["b" + p.id] || null;
    order[i] = { pos: p.pos, player, unknown: player ? null : { id: p.id, name: p.name } };
    if (!player) missing.push(p.name);
  });
  return { order, missing };
}

/** 로스터 응답 → [{id, name, pos, pitcher, hitter}] (투수/타자 구분; 투타 겸업은 둘 다 true) */
export function parseRoster(json) {
  return (json?.roster || []).filter((r) => r.person?.id).map((r) => {
    const type = r.position?.type || "";
    const two = type === "Two-Way Player" || r.position?.abbreviation === "TWP";
    return { id: r.person.id, name: r.person.fullName, pos: r.position?.abbreviation || null,
             pitcher: two || type === "Pitcher" || r.position?.abbreviation === "P", hitter: two || !(type === "Pitcher" || r.position?.abbreviation === "P") };
  });
}

async function getJson(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`MLB API 응답 오류 (${r.status})`);
  return r.json();
}

export async function fetchSchedule(dateIso) {
  const q = new URLSearchParams({ sportId: "1", date: dateIso, hydrate: "probablePitcher,lineups,officials" });
  return parseSchedule(await getJson(`${BASE}/schedule?${q}`));
}

export async function fetchBoxscore(pk) {
  return parseBoxscore(await getJson(`${BASE}/game/${pk}/boxscore`));
}

/** 라인업이 아직 발표되지 않은 팀용: 그 팀의 직전 경기(최근 14일 내 가장 최근 종료 경기) 선발 라인업. 없으면 null */
export async function fetchPreviousLineup(teamId, dateIso) {
  const day = (n) => new Date(Date.parse(dateIso + "T00:00:00Z") + n * 86400000).toISOString().slice(0, 10);
  const q = new URLSearchParams({ sportId: "1", teamId: String(teamId), startDate: day(-14), endDate: day(-1), gameType: "R" });
  const g = pickPreviousGame(parseSchedule(await getJson(`${BASE}/schedule?${q}`)), teamId, dateIso);
  if (!g) return null;
  const b = parseBoxscore(await getJson(`${BASE}/game/${g.pk}/boxscore`));
  const side = g.home.teamId === teamId ? "home" : "away";
  return b[side]?.lineup ? { lineup: b[side].lineup, date: g.date, pk: g.pk } : null;
}

/** 그날 1군(액티브) 로스터. 날짜를 주면 그 시점 기준이라 지난 경기도 같은 방식으로 불러올 수 있음 */
export async function fetchRoster(teamId, dateIso) {
  const q = new URLSearchParams({ rosterType: "active", date: dateIso });
  return parseRoster(await getJson(`${BASE}/teams/${teamId}/roster?${q}`));
}

/* ============================= 실시간 경기 (라이브 피드) ============================= */
const FEED = "https://statsapi.mlb.com/api/v1.1/game";


/* ----- 타석별 결과·주자 진루 ----- */
// MLB eventType → 앱 결과 종류(AB_OUTCOMES 의 key)
const EVENT_OUTCOME = {
  single: "1B", double: "2B", triple: "3B", home_run: "HR", walk: "BB", intent_walk: "BB", hit_by_pitch: "HBP",
  strikeout: "K", strikeout_double_play: "K", strikeout_triple_play: "K",
  grounded_into_double_play: "DP", double_play: "DP", triple_play: "TP",
  sac_fly: "SF", sac_fly_double_play: "SF", sac_bunt: "SH", sac_bunt_double_play: "SH",
  field_error: "E", fielders_choice: "FC", fielders_choice_out: "FC", catcher_interf: "CI",
};
const TRAJ_OUTCOME = { ground_ball: "GO", bunt_grounder: "GO", bunt_ground_ball: "GO", line_drive: "LD", bunt_line_drive: "LD", fly_ball: "FO", popup: "FO", bunt_popup: "FO" };

/** 타석 하나 → {key, approx} (타석이 아니거나 분류 불가면 key=null). approx=true 는 추정(타구 종류 정보가 없어 설명문으로 판단 등) */
export function mapOutcome(play) {
  const ev = play?.eventType;
  if (!ev) return { key: null, approx: false };
  if (EVENT_OUTCOME[ev]) return { key: EVENT_OUTCOME[ev], approx: false };
  const batterOut = (() => { const r = (play.runners || []).find((x) => x.id === play.batterId); return r ? !!r.out : null; })();
  if (ev === "force_out") return { key: batterOut === false ? "FC" : "GO", approx: batterOut == null };
  if (ev === "field_out") {
    if (TRAJ_OUTCOME[play.traj]) return { key: TRAJ_OUTCOME[play.traj], approx: false };
    const d = String(play.desc || "").toLowerCase();
    if (/ground|bunt/.test(d)) return { key: "GO", approx: true };
    if (/line/.test(d)) return { key: "LD", approx: true };
    return { key: "FO", approx: true };
  }
  return { key: null, approx: false };   // 도루·견제·폭투·보크 등 타석 결과가 아닌 이벤트
}

/** 피드의 playEvents 한 건 → 투구 정보 {t(구종 코드), mph, call(판정 원문), b, s}. 투구가 아니면 null */
export function pitchOf(e) {
  if (!e || !(e.isPitch || e.details?.type?.code)) return null;
  const sp = e.pitchData?.startSpeed;
  return { t: e.details?.type?.code || null, mph: sp != null ? Number(sp) : null, call: e.details?.description || "", b: e.count ? (e.count.balls ?? 0) : null, s: e.count ? (e.count.strikes ?? 0) : null };   // 표시용: 볼넷(4볼)·삼진(3스트)까지 그대로
}
/** 교체 이벤트(투수 교체·대타·대주자·대수비·수비 위치 변경) {type, desc} — 아니면 null */
export function subOf(e) {
  if (!e || e.isPitch) return null;
  const et = e.details?.eventType || "";
  return /substitution|switch/.test(et) ? { type: et, desc: e.details?.description || "" } : null;
}
const POS_EN_KO = { "first base": "1루수", "second base": "2루수", "third base": "3루수", shortstop: "유격수", "left field": "좌익수", "center field": "중견수", "right field": "우익수", pitcher: "투수", catcher: "포수", "designated hitter": "지명타자" };
/** 교체 이벤트 설명(영문) → 한국어 한 줄. 모르는 형식은 원문 그대로 */
export function koreanSub(sub) {
  const d = (sub?.desc || "").trim().replace(/\.$/, "");
  if (!d) return "";
  let m;
  if ((m = d.match(/Pitching Change:\s*(.+?) replaces (.+)$/i))) return `투수 교체: ${m[2]} → ${m[1]}`;
  if ((m = d.match(/Pinch-hitter\s+(.+?) replaces (.+)$/i))) return `대타: ${m[2]} → ${m[1]}`;
  if ((m = d.match(/Pinch-runner\s+(.+?) replaces (.+)$/i))) return `대주자: ${m[2]} → ${m[1]}`;
  if ((m = d.match(/Defensive Substitution:\s*(.+?) replaces (.+?)(?:, batting \w+)?, playing (.+)$/i))) return `대수비: ${m[2]} → ${m[1]} (${POS_EN_KO[m[3].toLowerCase()] || m[3]})`;
  if ((m = d.match(/Defensive Switch:\s*(.+?) (?:remains in the game as|now playing|switches to)\s+(?:the\s+)?(.+)$/i))) return `수비 위치 변경: ${m[1]} → ${POS_EN_KO[m[2].toLowerCase().replace(/^(a|an)\s+/, "")] || m[2]}`;
  return d;
}
/** 판정 원문(영문) → 한국어 */
export function koreanCall(call) {
  const c = (call || "").toLowerCase();
  if (!c) return "";
  if (/hit by pitch/.test(c)) return "몸에 맞는 공";
  if (/in play/.test(c)) return /no out/.test(c) ? "인플레이 (출루)" : /run/.test(c) ? "인플레이 (득점)" : "인플레이 (아웃)";
  if (/foul tip/.test(c)) return "파울팁";
  if (/foul bunt|missed bunt/.test(c)) return "번트 파울";
  if (/foul/.test(c)) return "파울";
  if (/swinging/.test(c)) return "헛스윙";
  if (/called strike|automatic strike/.test(c)) return "루킹 스트라이크";
  if (/in dirt/.test(c)) return "볼 (원바운드)";
  if (/ball|pitchout|intent/.test(c)) return "볼";
  return call;
}
/** 경기 전체 투구에서 투수별 구종 개수 {투수id: {구종코드: n}} */
export function todayMixOf(allPlays) {
  const out = {};
  for (const pl of allPlays || []) {
    const pid = pl?.matchup?.pitcher?.id; if (pid == null) continue;
    for (const e of pl.playEvents || []) { const p = pitchOf(e); if (p?.t) { out[pid] = out[pid] || {}; out[pid][p.t] = (out[pid][p.t] || 0) + 1; } }
  }
  return out;
}

/** 피드의 allPlays → 완료된 타석 목록 [{idx, batterId, pitcherId, eventType, desc, rbi, traj, runners:[{id,end,out,ev}]}] */
export function parsePlays(allPlays) {
  const out = [];
  for (const pl of allPlays || []) {
    if (pl?.about?.isComplete === false) continue;
    const m = pl.matchup || {};
    let traj = null;
    for (const e of pl.playEvents || []) if (e?.hitData?.trajectory) traj = e.hitData.trajectory;
    out.push({
      idx: pl.about?.atBatIndex ?? out.length, batterId: m.batter?.id ?? null, pitcherId: m.pitcher?.id ?? null,
      eventType: pl.result?.eventType || null, desc: pl.result?.description || "", inning: pl.about?.inning ?? null, top: pl.about?.isTopInning !== false, batterName: m.batter?.fullName || null, pitcherName: m.pitcher?.fullName || null, rbi: pl.result?.rbi ?? 0, traj, pitches: (pl.playEvents || []).map(pitchOf).filter(Boolean), subs: (pl.playEvents || []).map(subOf).filter(Boolean),
      runners: (pl.runners || []).map((r) => ({ id: r.details?.runner?.id ?? null, name: r.details?.runner?.fullName || null, end: r.movement?.end ?? null, out: !!r.movement?.isOut, ev: r.details?.eventType || "" })),
    });
  }
  return out;
}

/** 완료된 타석들로부터 앱 기록을 계산: 타자·투수별 결과 로그, 타점·득점·도루 합계 */
export function summarizePlays(plays) {
  const entries = [];            // [{id, batterId, pitcherId, key}]
  const box = {};                // { 선수id: {rbi, runs, sb} }
  let unmapped = 0, approx = 0;
  const add = (id, f, n = 1) => { if (id == null) return; box[id] = box[id] || { rbi: 0, runs: 0, sb: 0 }; box[id][f] += n; };
  for (const pl of plays || []) {
    const { key, approx: ap } = mapOutcome(pl);
    const isPA = !!pl.eventType && !/^(stolen_base|caught_stealing|pickoff|wild_pitch|passed_ball|balk|other_advance|defensive_indiff|runner_double_play|other_out)/.test(pl.eventType);
    if (key) { entries.push({ id: "live-" + pl.idx, batterId: pl.batterId, pitcherId: pl.pitcherId, key }); if (ap) approx++; }
    else if (isPA) unmapped++;
    for (const r of pl.runners || []) {
      if (r.end === "score") add(r.id, "runs");
      if (/^stolen_base/.test(r.ev) && !r.out) add(r.id, "sb");
    }
    if (key && pl.rbi) add(pl.batterId, "rbi", pl.rbi);
  }
  return { entries, box, unmapped, approx };
}

/** 라이브 피드 응답 → 앱이 쓰는 현재 상황. 필드가 없으면 null/기본값으로 둡니다. */
export function parseLive(json) {
  const gd = json?.gameData, ld = json?.liveData, ls = ld?.linescore, box = ld?.boxscore;
  if (!ls) return null;
  const idOf = (o) => (o && o.id != null ? o.id : null);
  const out = {
    state: gd?.status?.abstractGameState || "", detail: gd?.status?.detailedState || "",
    inning: ls.currentInning || 1, top: ls.isTopInning !== false, outs: Math.min(3, ls.outs || 0),
    balls: Math.min(3, ls.balls || 0), strikes: Math.min(2, ls.strikes || 0),
    awayRuns: ls.teams?.away?.runs ?? 0, homeRuns: ls.teams?.home?.runs ?? 0,
    batterId: idOf(ls.offense?.batter), pitcherId: idOf(ls.defense?.pitcher),
    runners: { first: idOf(ls.offense?.first), second: idOf(ls.offense?.second), third: idOf(ls.offense?.third) },
    batterName: ls.offense?.batter?.fullName || null, pitcherName: ls.defense?.pitcher?.fullName || null,
    order: { away: null, home: null }, pitchCounts: {}, pitchers: { away: [], home: [] },
    plays: parsePlays(ld?.plays?.allPlays), todayMix: todayMixOf(ld?.plays?.allPlays),
    sig: (ld?.plays?.allPlays || []).reduce((n, pl) => n + 1 + (pl?.playEvents?.length || 0), 0),   // 타석 시작·공·이벤트가 하나 늘 때마다 (타석 종료 표시는 같은 단계로 묶음) 커지는 값 (리플레이 한 칸 단위 판별용)
    cur: (() => {   // 마지막(진행 중이거나 막 끝난) 타석의 공·이벤트별 카운트 — 한 공씩 되짚어 볼 때 사용
      const aps = ld?.plays?.allPlays || []; const last = aps[aps.length - 1];
      if (!last) return null;
      return { ab: last.about?.atBatIndex ?? aps.length - 1, inning: last.about?.inning ?? null, top: last.about?.isTopInning !== false, evs: (last.playEvents || []).map((e) => { const sub = subOf(e); return e?.count || sub ? { b: e.count ? Math.min(3, e.count.balls ?? 0) : null, s: e.count ? Math.min(2, e.count.strikes ?? 0) : null, pitch: pitchOf(e), sub } : null; }) };
    })(),
    line: {
      innings: (ls.innings || []).map((x) => ({ n: x.num, away: x.away?.runs ?? null, home: x.home?.runs ?? null })),
      away: { r: ls.teams?.away?.runs ?? 0, h: ls.teams?.away?.hits ?? 0, e: ls.teams?.away?.errors ?? 0, bb: box?.teams?.away?.teamStats?.batting?.baseOnBalls ?? null },
      home: { r: ls.teams?.home?.runs ?? 0, h: ls.teams?.home?.hits ?? 0, e: ls.teams?.home?.errors ?? 0, bb: box?.teams?.home?.teamStats?.batting?.baseOnBalls ?? null },
    },
  };
  for (const k of ["away", "home"]) {
    const t = box?.teams?.[k];
    if (!t) continue;
    const players = t.players || {};
    if (Array.isArray(t.battingOrder) && t.battingOrder.length) {
      out.order[k] = t.battingOrder.map((id) => {
        const p = players["ID" + id];
        return { id, name: p?.person?.fullName || String(id), pos: normPos(p?.position?.abbreviation) };
      });
    }
    out.pitchers[k] = (t.pitchers || []).slice();
    for (const id of t.pitchers || []) {
      const n = players["ID" + id]?.stats?.pitching?.pitchesThrown ?? players["ID" + id]?.stats?.pitching?.numberOfPitches;
      if (n != null) out.pitchCounts[id] = Number(n);
    }
  }
  // 타석이 이미 끝났는데 피드가 아직 그 타자를 현재 타자로 두고 있으면 '타석 종료' — 다음 타자로 넘김
  const aps = ld?.plays?.allPlays || []; const lastP = aps[aps.length - 1];
  out.ended = !!lastP && lastP.about?.isComplete === true && lastP.matchup?.batter?.id != null && lastP.matchup.batter.id === out.batterId && out.outs < 3;
  const ord = out.order[out.top ? "away" : "home"]; const oi = ord ? ord.findIndex((c) => c.id === out.batterId) : -1;
  out.nextBatter = oi >= 0 ? { id: ord[(oi + 1) % ord.length].id, name: ord[(oi + 1) % ord.length].name } : null;
  return out;
}

export async function fetchLive(pk, timecode = null) {
  const q = timecode ? `?timecode=${encodeURIComponent(timecode)}` : "";
  return parseLive(await getJson(`${FEED}/${pk}/feed/live${q}`));
}

/** 경기 중 기록된 시점(timecode) 목록 — 지난 경기를 처음부터 되돌려 보는(리플레이) 용도 */
export async function fetchTimestamps(pk) {
  const j = await getJson(`${FEED}/${pk}/feed/live/timestamps`);
  return Array.isArray(j) ? j : [];
}

/** 타석별 승리 확률 (api/v1/game/{pk}/winProbability): [{atBatIndex, homeTeamWinProbability, awayTeamWinProbability, homeTeamWinProbabilityAdded, leverageIndex?}] */
export function parseWinProb(arr) {
  const out = new Map();
  for (const x of Array.isArray(arr) ? arr : []) {
    const i = x?.atBatIndex ?? x?.about?.atBatIndex;
    if (i == null || x.homeTeamWinProbability == null || x.homeTeamWinProbabilityAdded == null) continue;
    out.set(i, { home: x.homeTeamWinProbability, away: x.awayTeamWinProbability ?? 100 - x.homeTeamWinProbability, homeAdded: x.homeTeamWinProbabilityAdded, li: x.leverageIndex ?? null });
  }
  return out;
}
/** 우리 팀 기준 승리 확률 변화: {added(%p), before, after}. mySide 는 "home" | "away" */
export function winProbForUs(wp, mySide) {
  if (!wp) return null;
  const after = mySide === "home" ? wp.home : wp.away;
  const added = mySide === "home" ? wp.homeAdded : -wp.homeAdded;
  return { added, before: after - added, after };
}
export async function fetchWinProbability(pk) {
  return parseWinProb(await getJson(`${BASE}/game/${pk}/winProbability`));
}

const POS_KO = [["first baseman", "1루수"], ["second baseman", "2루수"], ["third baseman", "3루수"], ["shortstop", "유격수"], ["left fielder", "좌익수"], ["center fielder", "중견수"], ["right fielder", "우익수"], ["pitcher", "투수"], ["catcher", "포수"]];
function positionsIn(desc) {
  const found = []; const low = (desc || "").toLowerCase();
  const re = new RegExp(POS_KO.map(([e]) => e).join("|"), "g"); let m;
  while ((m = re.exec(low))) found.push(POS_KO.find(([e]) => e === m[0])[1]);
  return found;
}
const EVENT_KO = {
  single: "안타", double: "2루타", triple: "3루타", home_run: "홈런", walk: "볼넷", intent_walk: "고의4구", hit_by_pitch: "몸에 맞는 공",
  strikeout: "삼진", strikeout_double_play: "삼진 + 병살", field_out: "아웃", force_out: "포스 아웃", grounded_into_double_play: "병살타", double_play: "병살타", triple_play: "삼중살",
  fielders_choice: "야수선택", fielders_choice_out: "야수선택 (아웃)", sac_fly: "희생플라이", sac_bunt: "희생번트", sac_fly_double_play: "희생플라이 + 병살", sac_bunt_double_play: "희생번트 + 병살",
  field_error: "실책 출루", catcher_interf: "포수 타격방해", batter_interference: "타자 방해",
  wild_pitch: "폭투", passed_ball: "포일", balk: "보크", other_advance: "주자 진루", defensive_indiff: "수비 무관심", runner_double_play: "주자 병살", other_out: "아웃",
};
const BASE_KO = { "2b": "2루", "3b": "3루", home: "홈" };
/** 완료된 타석(이벤트)을 한국어 한 줄로 요약 */
export function koreanPlay(pl) {
  if (!pl) return "";
  const et = pl.eventType || ""; const desc = pl.desc || ""; const low = desc.toLowerCase();
  const who = pl.batterName || "타자";
  const pos = positionsIn(desc);
  const traj = { ground_ball: "땅볼", line_drive: "직선타", fly_ball: "뜬공", popup: "팝플라이", bunt_grounder: "번트", bunt_popup: "번트", bunt_line_drive: "번트" }[pl.traj] || null;
  let main;
  if (/^(stolen_base|caught_stealing|pickoff)/.test(et)) {
    const r = (pl.runners || []).find((x) => /stolen_base|caught_stealing|pickoff/.test(x.ev || "")) || (pl.runners || [])[0];
    const nm = r?.name || "주자"; const base = BASE_KO[(et.match(/(2b|3b|home)$/) || [])[1]] || "";
    if (/^stolen_base/.test(et)) main = `${nm} 도루 성공${base ? ` (${base})` : ""}`;
    else if (/^caught_stealing/.test(et)) main = `${nm} 도루 실패 (아웃)`;
    else main = `${nm} 견제 ${/error/.test(et) ? "실책" : /caught/.test(et) ? "아웃" : "(아웃)"}`;
  } else if (["wild_pitch", "passed_ball", "balk", "other_advance", "defensive_indiff", "runner_double_play", "other_out"].includes(et)) {
    main = `${EVENT_KO[et]}${(pl.runners || []).find((x) => x.name)?.name ? ` — ${(pl.runners || []).find((x) => x.name).name}` : ""}`;
  } else if (et === "strikeout" || et === "strikeout_double_play") {
    const how = /called out on strikes|looking/.test(low) ? "루킹" : /swinging/.test(low) ? "헛스윙" : /foul tip/.test(low) ? "파울팁" : /bunt/.test(low) ? "번트 파울" : "";
    main = `${who} 삼진${how ? ` (${how})` : ""}${et === "strikeout_double_play" ? " + 병살" : ""}`;
  } else if (["single", "double", "triple"].includes(et)) {
    main = `${who} ${EVENT_KO[et]}${traj ? ` (${traj}` : ""}${pos[0] ? `${traj ? ", " : " ("}${pos[0]} 방면` : ""}${traj || pos[0] ? ")" : ""}`;
  } else if (et === "home_run") {
    main = `${who} 홈런${pl.rbi ? ` (${pl.rbi}점)` : ""}`;
  } else if (["field_out", "force_out", "grounded_into_double_play", "double_play", "triple_play", "sac_fly", "sac_bunt", "fielders_choice_out", "sac_fly_double_play", "sac_bunt_double_play"].includes(et)) {
    let label = EVENT_KO[et];
    if (et === "field_out") label = /pops out/.test(low) ? "팝플라이 아웃" : /flies out|fly out/.test(low) ? "뜬공 아웃" : /lines out/.test(low) ? "직선타 아웃" : /grounds out/.test(low) ? "땅볼 아웃" : /bunt/.test(low) ? "번트 아웃" : /out/.test(low) ? "아웃" : label;
    main = `${who} ${label}${pos.length ? ` (${pos.join("→")})` : ""}`;
  } else if (EVENT_KO[et]) {
    main = `${who} ${EVENT_KO[et]}${pos.length ? ` (${pos.join("→")})` : ""}`;
  } else {
    return desc;
  }
  const scored = (pl.runners || []).filter((r) => r.end === "score" && r.name).map((r) => r.name);
  const bits = [main];
  if (pl.rbi && et !== "home_run") bits.push(`${pl.rbi}타점`);
  if (scored.length) bits.push(`득점: ${scored.join(", ")}`);
  if (pl.pitcherName && !/^(stolen|caught|pickoff|wild|passed|balk|other|defensive|runner)/.test(et)) bits.push(`투수 ${pl.pitcherName}`);
  return bits.join(" · ");
}

/** 타석의 앞쪽 k개 이벤트까지만 반영했을 때의 카운트 (k=0이면 0-0) */
export function countAfter(cur, k) {
  let b = 0, s = 0;
  for (let i = 0; i < Math.min(k, (cur?.evs || []).length); i++) { const c = cur.evs[i]; if (c && c.b != null) { b = c.b; s = c.s; } }
  return { balls: b, strikes: s };
}

/** /people/{id}/stats?stats=gameLog 응답 → 등판 날짜 목록 ["YYYY-MM-DD", ...] */
export function parseGameLogDates(json) {
  const splits = json?.stats?.[0]?.splits;
  return Array.isArray(splits) ? splits.map((x) => x?.date).filter((d) => /^\d{4}-\d{2}-\d{2}$/.test(d || "")) : [];
}
/** 기준일(경기일) 전날부터 거꾸로, 하루도 빠짐없이 등판한 날 수 (어제만 던졌으면 1, 어제 안 던졌으면 0) */
export function consecBefore(dates, gameDate) {
  const set = new Set(dates || []); const base = Date.parse(`${gameDate}T00:00:00Z`);
  if (!Number.isFinite(base)) return null;
  let n = 0;
  for (let i = 1; i <= 30; i++) { if (set.has(new Date(base - i * 86400000).toISOString().slice(0, 10))) n++; else break; }
  return n;
}
const _logCache = new Map();
/** 투수의 시즌 등판 날짜 목록 (한 번 받은 결과는 저장, 실패는 저장하지 않음) */
export async function fetchPitcherLogDates(playerId, season) {
  const key = `${playerId}|${season}`;
  if (_logCache.has(key)) return _logCache.get(key);
  const q = new URLSearchParams({ stats: "gameLog", group: "pitching", season: String(season), sportId: "1" });
  const dates = parseGameLogDates(await getJson(`${BASE}/people/${playerId}/stats?${q}`));
  _logCache.set(key, dates);
  return dates;
}

/** /people/{id}/stats?stats=season 응답 → 시즌 기록 객체 (이적 등으로 팀별 기록이 나뉘면 합계(팀 정보 없는 줄)를 우선) */
export function parseSeasonStats(json) {
  const splits = json?.stats?.[0]?.splits;
  if (!Array.isArray(splits) || !splits.length) return null;
  const pick = splits.find((x) => !x.team) || splits[splits.length - 1];
  return pick?.stat || null;
}
const _seasonCache = new Map();
/** 선수 시즌 기록. group: "hitting" | "pitching". 한 번 받은 결과는 저장해 둡니다(실패는 저장하지 않음). */
export async function fetchSeasonStats(playerId, group, season, sportId = 1) {
  const key = `${playerId}|${group}|${season}|${sportId}`;
  if (_seasonCache.has(key)) return _seasonCache.get(key);
  const q = new URLSearchParams({ stats: "season", group, season: String(season), sportId: String(sportId) });
  const stat = parseSeasonStats(await getJson(`${BASE}/people/${playerId}/stats?${q}`));
  _seasonCache.set(key, stat);
  return stat;
}

/** /people/{id} 응답 → {bats, throws, pos, name}. 앱 데이터에 없는 선수의 투타 손·포지션 표시용 */
export function parsePersonInfo(json) {
  const p = json?.people?.[0];
  if (!p) return null;
  return { name: p.fullName || null, bats: p.batSide?.code || null, throws: p.pitchHand?.code || null, pos: p.primaryPosition?.abbreviation || null };
}
const _personCache = new Map();
export async function fetchPersonInfo(playerId) {
  if (_personCache.has(playerId)) return _personCache.get(playerId);
  const info = parsePersonInfo(await getJson(`${BASE}/people/${playerId}`));
  _personCache.set(playerId, info);
  return info;
}
/** 마이너리그 단계 (MLB Stats API sportId) */
const MINOR_LEVELS = [[11, "AAA"], [12, "AA"], [13, "High-A"], [14, "A"], [16, "Rookie"]];
const _minorCache = new Map();
/** 그 시즌 마이너리그 기록 → [{level, stat}] (뛰지 않은 단계는 제외). 모든 단계 요청이 실패하면 오류를 던집니다. */
export async function fetchMinorStats(playerId, group, season) {
  const key = `${playerId}|${group}|${season}`;
  if (_minorCache.has(key)) return _minorCache.get(key);
  const res = await Promise.allSettled(MINOR_LEVELS.map(([id]) => fetchSeasonStats(playerId, group, season, id)));
  if (res.every((r) => r.status === "rejected")) throw new Error("마이너 기록 요청 실패");
  const out = res.map((r, i) => (r.status === "fulfilled" && r.value ? { level: MINOR_LEVELS[i][1], stat: r.value } : null)).filter(Boolean);
  _minorCache.set(key, out);
  return out;
}
