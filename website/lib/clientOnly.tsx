import { useEffect, useState, type ComponentType } from "react";

/**
 * A part that only a browser can draw (the 3D scenes). Its code is fetched once the page is running,
 * so the page is written without it. If the code cannot be fetched, whatever stands in its place stays.
 */
export function clientOnly<P extends object>(load: () => Promise<{ default: ComponentType<P> }>) {
  return function ClientOnly(props: P) {
    const [Part, setPart] = useState<ComponentType<P> | null>(null);
    useEffect(() => {
      let gone = false;
      load().then((m) => { if (!gone) setPart(() => m.default); }, () => {});
      return () => { gone = true; };
    }, []);
    return Part ? <Part {...props} /> : null;
  };
}
