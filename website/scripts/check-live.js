// npm run check-live                            checks the real site
// npm run check-live -- http://127.0.0.1:4320   checks another copy
// It only reads pages.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { root, settings } from "./site.js";

/** Everything wrong with the site at `base`; an empty list means it is healthy. */
export async function checkLive(base) {
  const wrong = [];
  const check = async (name, work) => {
    try { if (!(await work())) wrong.push(name); } catch (error) { wrong.push(`${name}: ${error.message}`); }
  };
  const get = (path) => fetch(base + path, { redirect: "manual", signal: AbortSignal.timeout(10_000) });
  const { winner_accuracy } = JSON.parse(readFileSync(join(root, "data/headline.json"), "utf8"));

  await check("the page with its headline figure", async () => {
    const answer = await get("/");
    return answer.status === 200 && (await answer.text()).includes(`${(winner_accuracy.model * 100).toFixed(1)}%`);
  });
  await check("its scripts, styles and fonts", async () => {
    const files = new Set((await (await get("/")).text()).match(/\/_astro\/[\w.-]+/g));
    const answers = await Promise.all([...files].map(get));
    return files.size > 5 && answers.every((a) => a.status === 200);
  });
  await check("the security policy", async () => {
    const policy = (await get("/")).headers.get("content-security-policy") ?? "";
    return /script-src 'self' 'sha256-/.test(policy) && !/script-src[^;]*unsafe/.test(policy);
  });
  await check("missing pages give 404", async () => (await get("/no-such-page")).status === 404);
  return wrong;
}

if (import.meta.main) {
  const base = process.argv[2] ?? settings().siteUrl;
  const wrong = await checkLive(base);
  console.log(wrong.length ? `Problems at ${base}:\n${wrong.map((w) => `  - ${w}`).join("\n")}` : `All good at ${base}`);
  process.exitCode = wrong.length ? 1 : 0;
}
