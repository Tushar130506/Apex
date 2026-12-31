import { defineConfig } from "cf/config";
import { readFileSync } from "node:fs";

const site = JSON.parse(readFileSync(new URL("./site.config.json", import.meta.url), "utf8"));

// Plain files only: no code runs at Cloudflare. The headers sent with them are in public/_headers.
export default defineConfig({
  worker: {
    name: "apex", // also the first word of the address
    compatibilityDate: "2026-12-17",
    assets: { notFoundHandling: "404-page" },
    // "online" in site.config.json. While it is false, nobody can reach the site.
    // scripts/deploy.js sets SITE_OFFLINE to take the first version down if it fails its check.
    workersDev: site.online && !process.env.SITE_OFFLINE,
    previewUrls: false,
  },
});
