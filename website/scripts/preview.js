// npm run build, then npm run preview: the finished site on this PC, with the real security headers.
import { serve } from "./site.js";

const { url } = await serve(Number(process.env.PORT ?? 4320));
console.log(`APEX is at ${url} (only on this PC). Press Ctrl+C to stop.`);
