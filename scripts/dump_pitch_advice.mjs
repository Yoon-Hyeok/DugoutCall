// 앱의 recommend() 결과를 JSON 으로 덤프 — data-pipeline/63_check_app_pitch_advice.py 가 호출한다.
//   node scripts/dump_pitch_advice.mjs <입력.json> <출력.json>
import fs from "node:fs";
import { recommend } from "../src/pitchAdvice.js";

const rd = (f) => JSON.parse(fs.readFileSync(new URL(`../src/data/${f}.json`, import.meta.url)));
const data = {
  PITCHER_ARSENAL: rd("pitcher_arsenal"), PITCHER_COUNT_MIX: rd("pitcher_count_mix"), PITCHER_PITCH_ZONE: rd("pitcher_pitch_zone"),
  PITCHER_PITCH_METRICS: rd("pitcher_pitch_metrics"), BATTER_PITCH_METRICS: rd("batter_pitch_metrics"), LEAGUE_PITCH_METRICS: rd("league_pitch_metrics"),
  BATTER_ZONE: rd("batter_zone"), LEAGUE_ZONE: rd("league_zone"), BATTER_PROFILE2: rd("batter_profile"),
};
const [inp, outp] = process.argv.slice(2);
const combos = JSON.parse(fs.readFileSync(inp, "utf8"));
const out = combos.map((c) => {
  const r = recommend(data, c);
  if (!r.ok) return { ok: false };
  const ty = (a) => (a || []).map((x) => x.type);
  return {
    ok: true, look: ty(r.look), avoid: ty(r.avoid), throw: ty(r.throw), zones: (r.zones || []).map((z) => `${z.type}:${z.zone}`),
    rows: r.rows.map((x) => ({ type: x.type, p: x.p, value: x.value, swingValue: x.swingValue, index: x.index })),
  };
});
fs.writeFileSync(outp, JSON.stringify(out));
