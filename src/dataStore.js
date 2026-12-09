// 모든 정적 데이터(JSON)를 불러와 앱 전역에서 쓰는 이름으로 다시 export 합니다.
// 데이터는 /src/data/*.json 이고, 만드는 과정은 /data-pipeline 을 참고하세요.

import batters from "./data/batters.json";
import pitchers from "./data/pitchers.json";
import teams from "./data/teams.json";
import modelParams from "./data/model_params.json";
import batterProfile from "./data/batter_profile.json";
import pitcherProfile from "./data/pitcher_profile.json";
import pitcherFinisher from "./data/pitcher_finisher.json";
import pitcherArsenal from "./data/pitcher_arsenal.json";
import batterPitchtype from "./data/batter_pitchtype.json";
import pitcherZone from "./data/pitcher_zone.json";
import batterZone from "./data/batter_zone.json";
import leagueZone from "./data/league_zone.json";
import pitcherUsageSeason from "./data/pitcher_usage_season.json";
import pitchLocations from "./data/pitch_locations.json";
import battedBalls from "./data/batted_balls.json";
import barrelZone from "./data/barrel_zone.json";
import batterSwingLoc from "./data/batter_swing_loc.json";
import pitchMovement from "./data/pitch_movement.json";
import pitchValue from "./data/pitch_value.json";
import leagueMovement from "./data/league_movement.json";
import savantBatter from "./data/savant_batter.json";
import savantPitcher from "./data/savant_pitcher.json";
import bvp from "./data/bvp.json";
import parkDelta from "./data/park_delta.json";
import sprintSpeed from "./data/sprint_speed.json";
import fielderDefense from "./data/fielder_defense.json";
import catcherCs from "./data/catcher_cs.json";
import pitcherCountMix from "./data/pitcher_count_mix.json";
import pitcherPitchZone from "./data/pitcher_pitch_zone.json";
import pitcherPitchMetrics from "./data/pitcher_pitch_metrics.json";
import batterPitchMetrics from "./data/batter_pitch_metrics.json";
import leaguePitchMetrics from "./data/league_pitch_metrics.json";
import leverageTable from "./data/leverage.json";
import batterSpray from "./data/batter_spray.json";
import rolePitchBuckets from "./data/role_pitch_buckets.json";
import umpireZones from "./data/umpire_zones.json";
import restEffects from "./data/rest_effects.json";

/* ============================= 실데이터 ============================= */
export const BATTERS = batters;
export const PITCHERS = pitchers;
export const TEAMS = teams;
export const MODEL_PARAMS = modelParams;
export const BATTER_PROFILE2 = batterProfile;
export const PITCHER_PROFILE2 = pitcherProfile;
export const PITCHER_FINISHER = pitcherFinisher;
export const PITCHER_ARSENAL = pitcherArsenal;
export const BATTER_PITCHTYPE = batterPitchtype;
export const PITCHER_ZONE = pitcherZone;
export const BATTER_ZONE = batterZone;
export const PITCHER_USAGE_SEASON = pitcherUsageSeason;   // {투수번호: {시즌: {L|R: {n, mix}}}} 시즌별 구종 비율 (15a번 → 24번)
export const BATTER_SWING_LOC = batterSwingLoc;   // {타자번호: {시즌: {nc, nw, c: [x,z,…], w: [x,z,…] 0.1피트}}} 타격(맞힌 공)·헛스윙 위치 표본 (15d번 → 24번)
export const BATTED_BALLS = battedBalls;   // {타자번호: {시즌: {n, p: [속도×10, 발사각×10, 배럴(0/1), …]}}} 인플레이 타구 표본 (15e번 → 24번)
export const BARREL_ZONE = barrelZone;   // {정수 mph: [최소 발사각, 최대 발사각]} 배럴 영역 윤곽 (15e번 → 24번)
export const PITCH_VALUE = pitchValue;   // {투수번호: {시즌: {구종: [투구 수, RV/100]}}} Savant 구종별 런 밸류, 클수록 투수에게 좋음 (23b번 → 24번)
export const PITCH_MOVEMENT = pitchMovement;   // {투수번호: {시즌: {h, a(팔 각도), N, t: {구종: {n, v(mph), m: [x,z,…] 0.5인치, 3루 쪽이 +x(앱이 포수 시점으로 뒤집어 그림)}}}}} (15c번 → 24번)
export const LEAGUE_MOVEMENT = leagueMovement;   // {시즌: {R|L: {구종: {n, x, z, v}}}} 리그 평균 무브먼트(인치)·구속
export const PITCH_LOCATIONS = pitchLocations;   // {투수번호: {시즌: {구종: {n, p: [x,z,…] 0.1피트}}}} 투구 위치 표본 (15b번 → 24번)
export const SAVANT_BATTER = savantBatter;    // {선수번호: {연도: {p: {지표: 퍼센타일}, v: {지표: 수치}}}} — Savant 퍼센타일 (23a번 → 24번)
export const SAVANT_PITCHER = savantPitcher;
export const LEAGUE_ZONE = leagueZone;   // 존별 리그 평균 타구 질. 코스 순위의 기준(58·59번). 16번 league_zone.csv → 24번
export const BVP_MAP = bvp;
export const PARK_DELTA = parkDelta;   // 구장 효과 가산값(실제 wOBA − xwOBA 구장 평균, 수축). 22_park_effect.py
export const SPRINT_SPEED = sprintSpeed;
export const FIELDER_DEFENSE = fielderDefense;
export const CATCHER_CS = catcherCs;
export const PITCHER_COUNT_MIX = pitcherCountMix;
export const PITCHER_PITCH_ZONE = pitcherPitchZone;
export const PITCHER_PITCH_METRICS = pitcherPitchMetrics;
export const BATTER_PITCH_METRICS = batterPitchMetrics;
export const LEAGUE_PITCH_METRICS = leaguePitchMetrics;
export const LEVERAGE_TABLE = leverageTable;
export const BATTER_SPRAY = batterSpray;
export const ROLE_PITCH_BUCKETS = rolePitchBuckets;
export const REST_EFFECTS = restEffects;     // 연투·최근 투구량이 구원 성적에 주는 영향 (리그 데이터)
export const UMPIRE_ZONES = umpireZones;   // 주심별 존 경향 (없으면 빈 객체 → 주심 선택 UI 숨김)

export const FEATURE_LABELS = {
  b_ev: "타자 평균 타구속도",
  b_vs_arsenal: "타자-구종 상성", b_vs_zone: "타자-존 상성",
  p_velo: "투수 평균 구속", p_ext: "투수 익스텐션",
  p_evallowed: "투수 허용 타구속도", p_hardhitallowed: "투수 허용 하드히트율",
  platoon: "동일 손 매칭",
};
export const rawId = (player) => player.id.slice(1);
export const LINEUP_POS = ["C", "1B", "2B", "3B", "SS", "LF", "CF", "RF", "DH"];
export const FIELD_POS = ["1B", "2B", "3B", "SS", "LF", "CF", "RF"];
