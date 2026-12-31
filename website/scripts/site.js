// What the other scripts share: the settings, and the finished site served the way Cloudflare serves it.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { convertV4MiniflareOptions, Miniflare } from "miniflare";

export const root = join(import.meta.dirname, "..");
export const built = join(root, ".cloudflare/output/v1/workers/default");
export const settings = () => JSON.parse(readFileSync(join(root, "site.config.json"), "utf8"));

export async function serve(port = 0) {
  const { name, compatibilityDate, assets } = JSON.parse(readFileSync(join(built, "worker.config.json"), "utf8"));
  const site = new Miniflare(convertV4MiniflareOptions({
    host: "127.0.0.1",
    port,
    workers: [{
      name,
      compatibilityDate,
      modules: true,
      script: "export default { fetch: (request, env) => env.ASSETS.fetch(request) }",
      assets: { directory: join(built, "assets"), binding: "ASSETS", routerConfig: { has_user_worker: true }, assetConfig: { not_found_handling: assets.notFoundHandling } },
    }],
  }));
  return { url: (await site.ready).origin, close: () => site.dispose() };
}
