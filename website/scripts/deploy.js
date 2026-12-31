// npm run deploy                 tests, publishes and checks the site
// npm run deploy -- --offline    takes the site down ("online": false in site.config.json)
// If the new version fails its check, the version before it comes back. The versions from before the move to Astro cannot come
// back by themselves, so for the first publish use: npm run deploy -- --first. If that one fails its check, the site goes offline.
import { spawnSync } from "node:child_process";
import { join } from "node:path";
import { checkLive } from "./check-live.js";
import { root, settings } from "./site.js";

const WORKER = "apex";
const has = (flag) => process.argv.includes(flag);
const stop = (why) => { console.error(`Stopped: ${why}`); process.exit(1); };

/** The version in charge now, from Cloudflare's list of deployments, newest first. Null if the answer is not understood. */
export function currentVersion(text) {
  try {
    const answer = JSON.parse(text);
    const list = answer.deployments ?? answer.result?.deployments ?? answer.result ?? answer;
    return list[0].versions.toSorted((a, b) => b.percentage - a.percentage)[0].version_id ?? null;
  } catch { return null; }
}

/** Why this must not go ahead, or null if it may. */
export function notReady({ online, offline }) {
  if (offline && online) return 'set "online" to false in site.config.json first.';
  if (!offline && !online) return '"online" is false in site.config.json, so the site stays private. Set it to true to publish, or add -- --offline to take the site down.';
  return null;
}

async function main() {
  const { online, siteUrl } = settings();
  const offline = has("--offline"), first = has("--first");
  const cf = (args, env = {}) => spawnSync(process.execPath, [join(root, "node_modules/cf/bin/cf"), ...args], { cwd: root, stdio: ["inherit", "pipe", "inherit"], encoding: "utf8", env: { ...process.env, CI: "1", ...env } });
  const npm = (command, env = {}) => spawnSync(`npm ${command}`, { cwd: root, shell: true, stdio: "inherit", env: { ...process.env, ...env } }).status === 0;

  const reason = notReady({ online, offline });
  if (reason) stop(reason);
  const previous = first || offline ? null : currentVersion(cf(["workers", "deployments", "list", "--worker", WORKER]).stdout);
  if (!first && !offline && !previous) stop("could not tell which version is live, so there would be no way back.");

  console.log("1/3 Testing");
  if (!npm("test")) stop("a test failed. Nothing was published.");
  console.log("2/3 Publishing");
  const sent = cf(["deploy", "--prebuilt"]);
  if (sent.status !== 0) { console.error(sent.stdout); stop("publishing failed. Look in Cloudflare to see which version is live."); }

  console.log("3/3 Checking the live site");
  let wrong;
  for (let i = 0; i < 12; i++) { // a new version takes a few seconds to reach everyone, and a new address a little longer
    await new Promise((r) => setTimeout(r, 5000));
    wrong = await checkLive(siteUrl);
    if (offline ? wrong.length > 2 : !wrong.length) { console.log(offline ? "The site is offline." : "The site is live and healthy."); return; }
  }
  if (offline) stop(`${siteUrl} still answers. In Cloudflare, open Workers, ${WORKER}, Domains, and remove the address.`);
  console.error(`The new version has problems:\n${wrong.map((w) => `  - ${w}`).join("\n")}`);
  if (first) {
    const env = { SITE_OFFLINE: "1" };
    if (npm("run build", env) && cf(["deploy", "--prebuilt"], env).status === 0) stop('the site is offline again. Set "online" to false until this is fixed.');
    stop(`taking it offline failed too. In Cloudflare, open Workers, ${WORKER}, Domains, and remove the address.`);
  }
  const back = cf(["workers", "deployments", "create", "--worker", WORKER, "--strategy", "percentage", "--versions", JSON.stringify([{ version_id: previous, percentage: 100 }])]);
  stop(back.status === 0 ? `the previous version (${previous}) is live again.` : `going back failed too. In Cloudflare, open Workers, ${WORKER}, Deployments, and choose ${previous}.`);
}

if (import.meta.main) await main().catch((error) => stop(error.message));
