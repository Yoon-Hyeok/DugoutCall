// 최근 N일(기본 7) MLB 경기에 출전한 선수 중 앱 데이터(src/data)에 없는 선수를 찾습니다.
// 사용: node scripts/find_unknown_players.mjs [일수]
import { readFileSync } from "node:fs";

const DAYS = Number(process.argv[2]) || 7;
const BASE = "https://statsapi.mlb.com/api/v1";
const load = (f) => JSON.parse(readFileSync(new URL(`../src/data/${f}`, import.meta.url), "utf8"));
const batters = new Set(load("batters.json").map((p) => String(p.id).replace(/^b/, "")));
const pitchers = new Set(load("pitchers.json").map((p) => String(p.id).replace(/^p/, "")));

const iso = (d) => d.toISOString().slice(0, 10);
const end = new Date(), start = new Date(end.getTime() - DAYS * 864e5);
const get = async (u) => { const r = await fetch(u); if (!r.ok) throw new Error(`${r.status} ${u}`); return r.json(); };

const sched = await get(`${BASE}/schedule?sportId=1&startDate=${iso(start)}&endDate=${iso(end)}&gameType=R,F,D,L,W`);
const games = (sched.dates || []).flatMap((d) => d.games || []).filter((g) => g.status?.abstractGameState === "Final");
console.log(`${iso(start)} ~ ${iso(end)} 종료된 경기 ${games.length}개 확인 중…`);

const found = new Map();   // id -> {name, team, role:Set, games}
for (const g of games) {
  const box = await get(`${BASE}/game/${g.gamePk}/boxscore`);
  for (const side of ["home", "away"]) {
    const t = box.teams?.[side]; if (!t) continue;
    for (const p of Object.values(t.players || {})) {
      const id = String(p.person?.id);
      const bat = (p.stats?.batting?.plateAppearances ?? 0) > 0, pit = (p.stats?.pitching?.battersFaced ?? 0) > 0;
      const miss = [];
      if (bat && !batters.has(id)) miss.push("타자");
      if (pit && !pitchers.has(id)) miss.push("투수");
      if (!miss.length) continue;
      const e = found.get(id) || { name: p.person.fullName, team: t.team?.abbreviation || t.team?.name, roles: new Set(), games: 0 };
      miss.forEach((m) => e.roles.add(m)); e.games++; found.set(id, e);
    }
  }
}
const rows = [...found].sort((a, b) => b[1].games - a[1].games);
console.log(`\n앱 데이터에 없는 선수 ${rows.length}명`);
for (const [id, e] of rows) console.log(`${id}\t${e.name}\t${e.team}\t${[...e.roles].join("/")}\t${e.games}경기`);
