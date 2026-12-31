import react from "@vitejs/plugin-react";
import path from "node:path";
import { defineConfig } from "vitest/config";

const resolve = { alias: { "@": path.resolve(import.meta.dirname) } };

export default defineConfig({
  test: {
    projects: [
      { plugins: [react()], resolve, test: { name: "parts", include: ["lib/**/*.test.{ts,tsx}", "components/**/*.test.{ts,tsx}"], environment: "jsdom", setupFiles: ["./vitest.setup.ts"] } },
      // These read the finished site, so run "npm run build" first ("npm test" does).
      { resolve, test: { name: "site", include: ["test/**/*.test.ts"], environment: "node" } },
    ],
  },
});
