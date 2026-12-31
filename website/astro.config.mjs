import cloudflare from "@astrojs/cloudflare";
import react from "@astrojs/react";
import { defineConfig } from "astro/config";
import { createHash } from "node:crypto";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const site = JSON.parse(readFileSync(new URL("./site.config.json", import.meta.url), "utf8"));

// Astro writes a few small scripts into the page to start its interactive parts. This lists the fingerprint of each one in the
// security policy, so a browser runs those and refuses any other script written inside a page.
const scriptFingerprints = {
  name: "script-fingerprints",
  hooks: {
    "astro:build:done": ({ dir }) => {
      const root = fileURLToPath(dir);
      const found = new Set();
      for (const file of readdirSync(root, { recursive: true }).filter((f) => f.endsWith(".html"))) {
        for (const [, attributes, code] of readFileSync(root + file, "utf8").matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)) {
          if (!/\bsrc=/.test(attributes)) found.add(`'sha256-${createHash("sha256").update(code).digest("base64")}'`);
        }
      }
      const headers = readFileSync(root + "_headers", "utf8");
      if (headers.split("script-src 'self';").length !== 2) throw new Error("public/_headers must contain script-src 'self'; once");
      writeFileSync(root + "_headers", headers.replace("script-src 'self';", `script-src ${["'self'", ...[...found].sort()].join(" ")};`));
    },
  },
};

export default defineConfig({
  site: site.siteUrl,
  srcDir: "./app",
  output: "static",
  adapter: cloudflare({ imageService: "passthrough", prerenderEnvironment: "node" }),
  integrations: [react(), scriptFingerprints],
  session: false,
  devToolbar: { enabled: false },
  vite: { resolve: { alias: { "@": fileURLToPath(new URL(".", import.meta.url)).replace(/[\\/]$/, "") } } },
});
