// 실행: node tests/bullpen.test.mjs
import { bullpenStatus, MAX_CONSEC } from "../src/bullpen.js";
let ok = 0, bad = 0; const t = (n, c) => { c ? ok++ : (bad++, console.log("FAIL", n)); };
const e = JSON.parse((await import("fs")).readFileSync(new URL("../src/data/rest_effects.json", import.meta.url)));
const L = (n) => bullpenStatus(e, n);
t("0", L(0).level === "ok" && L(0).text === "연투 아님"); t("1", L(1).level === "ok"); t("2", L(2).level === "caution"); t("3", L(3).level === "rest");
t("cap", L(9).consec === MAX_CONSEC); t("neg", L(-2).consec === 0); t("nan", L("x").consec === 0);
t("no effects", bullpenStatus(undefined, 3).eff.length === 0);
t("sig shown", bullpenStatus({ consec: { "2": { dx: 0.03, se: 0.005, dv: -0.2 } } }, 2).eff.length === 1);
t("share 3+ rare", L(3).share > 0 && L(3).share < 0.0001); t("share 2 ~0.45%", Math.abs(L(2).share - 0.0045) < 0.0005); t("share 0 majority", L(0).share > 0.8); t("share none", bullpenStatus(undefined, 3).share === null);
console.log(ok, "passed", bad, "failed");
