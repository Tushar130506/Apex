"use client";

import { useEffect, useRef, useState } from "react";
import { PALETTE, css as cssColour } from "@/lib/palette";
import type { Track } from "@/lib/data";
import { lapTimeline, normaliseOutline, positionAt } from "@/lib/trackMotion";
import { wearAt } from "@/lib/wear";
import { lapsBehind, teamToken } from "@/lib/field";
import { disposeTree } from "./useStage";
import { canUseWebGL, useReducedMotion } from "./useReducedMotion";

const SIZE = 12;
export const STINT_LAPS = 30;

/** Flat SVG outline of the track: shown before WebGL starts and when it cannot. */
export function TrackOutline({ track }: { track: Track }) {
  const pts = normaliseOutline(track.outline, 100);
  const d = pts.map((p, i) => `${i ? "L" : "M"}${(p.x + 60).toFixed(1)} ${(p.z + 60).toFixed(1)}`).join("") + "Z";
  return (
    <svg viewBox="0 0 120 120" className="absolute inset-0 m-auto h-[80%] w-[80%]" aria-hidden="true">
      <path d={d} fill="none" stroke="var(--kerb-line)" strokeWidth="3.5" strokeLinejoin="round" />
      <path d={d} fill="none" stroke="var(--haze)" strokeWidth="0.6" strokeOpacity="0.6" strokeLinejoin="round" />
    </svg>
  );
}

type Props = {
  track: Track;
  /** Seconds a lap takes on new tyres, before wear slows it (for show). */
  lapSeconds?: number;
  onLap: (lap: number) => void;
  /** Index into track.field.teams of the team to pick out, if any. */
  selected?: number | null;
};

/** The field replayed on the real outline, one dot per team; reports each new lap through `onLap`. */
export default function LapScene({ track, lapSeconds = 9, onLap, selected = null }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const [live, setLive] = useState(false);
  const onLapRef = useRef(onLap);
  onLapRef.current = onLap;
  const selectedRef = useRef(selected);
  selectedRef.current = selected;
  const redraw = useRef<() => void>(() => {});
  useEffect(() => { redraw.current(); }, [selected]);

  useEffect(() => {
    const el = host.current;
    if (!el || !canUseWebGL()) return;
    let cancelled = false;
    let cleanup = () => {};

    import("three").then((T) => {
      if (cancelled) return;
      const renderer = new T.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(PALETTE.stage, 1);
      renderer.domElement.className = "block h-full w-full cursor-grab active:cursor-grabbing touch-pan-y";
      el.appendChild(renderer.domElement);

      const scene = new T.Scene();
      scene.fog = new T.Fog(PALETTE.stage, 18, 40);
      const camera = new T.PerspectiveCamera(36, 1, 0.1, 200);
      scene.add(new T.HemisphereLight(PALETTE.sky, PALETTE.ground, 2.2));
      const sun = new T.DirectionalLight(0xffffff, 2);
      sun.position.set(-6, 10, 6);
      scene.add(sun);
      scene.add(new T.GridHelper(60, 60, PALETTE.rule, PALETTE.raised));

      // ribbon along a smooth closed curve through the outline
      const pts = normaliseOutline(track.outline, SIZE);
      const curve = new T.CatmullRomCurve3(pts.map((p) => new T.Vector3(p.x, 0, p.z)), true, "centripetal");
      const M = 900;
      const samples = curve.getSpacedPoints(M).slice(0, M).map((v) => ({ x: v.x, z: v.z }));
      const W = 0.3, ribbon: number[] = [], idx: number[] = [], left: number[] = [], right: number[] = [];
      for (let i = 0; i <= M; i++) {
        const p = samples[i % M], q = samples[(i + 1) % M];
        const len = Math.hypot(q.x - p.x, q.z - p.z) || 1, nx = -(q.z - p.z) / len, nz = (q.x - p.x) / len;
        ribbon.push(p.x + nx * W, 0.01, p.z + nz * W, p.x - nx * W, 0.01, p.z - nz * W);
        left.push(p.x + nx * W, 0.02, p.z + nz * W);
        right.push(p.x - nx * W, 0.02, p.z - nz * W);
        if (i < M) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
      }
      const rg = new T.BufferGeometry();
      rg.setAttribute("position", new T.Float32BufferAttribute(ribbon, 3));
      rg.setIndex(idx);
      rg.computeVertexNormals();
      scene.add(new T.Mesh(rg, new T.MeshStandardMaterial({ color: PALETTE.well, roughness: 0.85, side: T.DoubleSide })));
      const edge = new T.LineBasicMaterial({ color: PALETTE.muted, transparent: true, opacity: 0.55 });
      for (const e of [left, right]) {
        const g = new T.BufferGeometry();
        g.setAttribute("position", new T.Float32BufferAttribute(e, 3));
        scene.add(new T.Line(g, edge));
      }
      const timeline = lapTimeline(samples, 6, 15);

      const trailN = 160;
      const tg = new T.BufferGeometry();
      tg.setAttribute("position", new T.BufferAttribute(new Float32Array(trailN * 3), 3));
      tg.setAttribute("color", new T.BufferAttribute(new Float32Array(trailN * 3), 3));
      const trail = new T.Line(tg, new T.LineBasicMaterial({ vertexColors: true }));
      trail.frustumCulled = false;
      scene.add(trail);

      // one dot per team, in the team's colour token from globals.css
      const teams = track.field.teams;
      const css = getComputedStyle(document.documentElement);
      const colourOf = (team: string) => css.getPropertyValue(teamToken(team)).trim() || cssColour(PALETTE.muted);
      const dotGeo = new T.SphereGeometry(0.17, 20, 14);
      const ringGeo = new T.TorusGeometry(0.34, 0.035, 8, 32);
      const ringMat = new T.MeshBasicMaterial({ color: PALETTE.ink });
      const dots = teams.map((_, i) => {
        const c = new T.Color(colourOf(teams[i].team));
        const m = new T.Mesh(dotGeo, new T.MeshStandardMaterial({ color: c, emissive: c, emissiveIntensity: 0.25, roughness: 0.4 }));
        const ring = new T.Mesh(ringGeo, ringMat);
        ring.rotation.x = Math.PI / 2;
        ring.visible = false;
        m.add(ring);
        scene.add(m);
        return { m, ring };
      });

      let yaw = 0.5, pitch = 0.85, auto = !reduce;
      const place = () => {
        const w = el.clientWidth, h = el.clientHeight, r = w < 640 ? 21 : 17;
        camera.aspect = w / h;
        camera.position.set(Math.sin(yaw) * Math.cos(pitch) * r, Math.sin(pitch) * r, Math.cos(yaw) * Math.cos(pitch) * r);
        camera.lookAt(0, 0, 0);
        camera.updateProjectionMatrix();
      };

      const slow = new T.Color(PALETTE.inter), hot = new T.Color(PALETTE.soft), tmp = new T.Color();
      let u = 0, lap = 1;
      const draw = () => {
        const p = positionAt(samples, timeline, u);
        const behind = lapsBehind(teams, lap - 1 + u);
        dots.forEach(({ m, ring }, i) => {
          const q = positionAt(samples, timeline, u - behind[i]);
          // a small sideways offset so teams side by side stay apart
          const side = ((i % 3) - 1) * 0.1;
          m.position.set(q.x - Math.sin(q.heading) * side, 0.17, q.z + Math.cos(q.heading) * side);
          const on = selectedRef.current === i;
          ring.visible = on;
          m.scale.setScalar(on ? 1.5 : selectedRef.current == null ? 1 : 0.8);
        });
        const tp = tg.attributes.position.array as Float32Array, tc = tg.attributes.color.array as Float32Array;
        const heat = Math.min(1, wearAt(track, lap) / 2.5);
        for (let k = 0; k < trailN; k++) {
          const s = samples[(p.index - k * 2 + M * 4) % M];
          tp[k * 3] = s.x; tp[k * 3 + 1] = 0.04; tp[k * 3 + 2] = s.z;
          tmp.copy(slow).lerp(hot, heat).multiplyScalar(1 - k / trailN);
          tc[k * 3] = tmp.r; tc[k * 3 + 1] = tmp.g; tc[k * 3 + 2] = tmp.b;
        }
        tg.attributes.position.needsUpdate = true;
        tg.attributes.color.needsUpdate = true;
        renderer.render(scene, camera);
      };

      let dragging = false, lx = 0, ly = 0;
      const cv = renderer.domElement;
      const down = (e: PointerEvent) => { dragging = true; auto = false; lx = e.clientX; ly = e.clientY; cv.setPointerCapture(e.pointerId); };
      const move = (e: PointerEvent) => {
        if (!dragging) return;
        yaw -= (e.clientX - lx) * 0.006;
        pitch = Math.max(0.2, Math.min(1.45, pitch + (e.clientY - ly) * 0.004));
        lx = e.clientX; ly = e.clientY;
        place();
        if (reduce) draw();
      };
      const up = () => { dragging = false; };
      cv.addEventListener("pointerdown", down);
      cv.addEventListener("pointermove", move);
      cv.addEventListener("pointerup", up);

      redraw.current = draw;
      const resize = () => { renderer.setSize(el.clientWidth, el.clientHeight, false); place(); draw(); };
      const ro = new ResizeObserver(resize);
      ro.observe(el);

      if (reduce) { u = 0.35; lap = 20; onLapRef.current(lap); }
      else onLapRef.current(1);
      resize();
      setLive(true);

      let raf = 0, last = performance.now(), visible = true;
      const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; });
      io.observe(el);
      const loop = (now: number) => {
        const dt = Math.min(0.05, (now - last) / 1000);
        last = now;
        if (visible) {
          u += dt / (lapSeconds * (1 + wearAt(track, lap) / 30));
          if (u >= 1) { u -= 1; lap = lap >= STINT_LAPS ? 1 : lap + 1; onLapRef.current(lap); }
          if (auto) { yaw += dt * 0.05; place(); }
          draw();
        }
        raf = requestAnimationFrame(loop);
      };
      if (!reduce) raf = requestAnimationFrame(loop);

      cleanup = () => {
        redraw.current = () => {};
        cancelAnimationFrame(raf);
        ro.disconnect();
        io.disconnect();
        cv.removeEventListener("pointerdown", down);
        cv.removeEventListener("pointermove", move);
        cv.removeEventListener("pointerup", up);
        disposeTree(scene);
        // free the context now, not at garbage collection, so remounts do not pile them up
        renderer.forceContextLoss();
        renderer.dispose();
        cv.remove();
      };
    });

    return () => { cancelled = true; cleanup(); setLive(false); };
  }, [track, lapSeconds, reduce]);

  return <div ref={host} className="absolute inset-0" aria-hidden="true" data-live={live || undefined} />;
}
