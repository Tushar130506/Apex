"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { flowVelocity } from "@/lib/flow";
import { buildCar, disposeTree } from "./car";
import { canUseWebGL, useReducedMotion } from "./useReducedMotion";

const STREAMLINES = 260;
const TRAIL = 28;

/**
 * The hero's 3D background: a generic car with airflow streamlines around it.
 * Shows `fallback` until WebGL is up, and keeps it if WebGL is unavailable.
 */
export default function AirflowScene({ fallback }: { fallback: ReactNode }) {
  const host = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const [live, setLive] = useState(false);

  useEffect(() => {
    const el = host.current;
    if (!el || !canUseWebGL()) return;
    let cancelled = false;
    let cleanup = () => {};

    import("three").then((T) => {
      if (cancelled) return;
      const renderer = new T.WebGLRenderer({ antialias: true });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(0x0f161b, 1);
      renderer.domElement.className = "block h-full w-full cursor-grab active:cursor-grabbing touch-pan-y";
      el.appendChild(renderer.domElement);

      const scene = new T.Scene();
      scene.fog = new T.Fog(0x0f161b, 9, 22);
      const camera = new T.PerspectiveCamera(32, 1, 0.1, 100);
      scene.add(new T.HemisphereLight(0xcfe3ff, 0x0b1014, 2.2));
      const key = new T.DirectionalLight(0xffffff, 2.4);
      key.position.set(-4, 6, 5);
      scene.add(key);
      const rim = new T.DirectionalLight(0xf0b43c, 1.4);
      rim.position.set(5, 2, -4);
      scene.add(rim);
      scene.add(new T.GridHelper(40, 80, 0x2a3a46, 0x18232b));
      const car = buildCar(T);
      scene.add(car);

      const pos = new Float32Array(STREAMLINES * (TRAIL - 1) * 6);
      const col = new Float32Array(pos.length);
      const geo = new T.BufferGeometry();
      geo.setAttribute("position", new T.BufferAttribute(pos, 3));
      geo.setAttribute("color", new T.BufferAttribute(col, 3));
      const lines = new T.LineSegments(geo, new T.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.85 }));
      lines.frustumCulled = false;
      scene.add(lines);

      const slow = new T.Color(0x4a7aa6), fast = new T.Color(0xf0b43c), tmp = new T.Color();
      type Trail = { x: Float32Array; y: Float32Array; z: Float32Array; s: Float32Array };
      const trails: Trail[] = [];
      const seed = (t: Trail, spread: boolean) => {
        const x = -5.5 - Math.random() * (spread ? 9 : 0.5);
        const y = 0.05 + Math.pow(Math.random(), 1.4) * 1.5;
        const z = (Math.random() - 0.5) * 2.6;
        t.x.fill(x); t.y.fill(y); t.z.fill(z); t.s.fill(1);
      };
      for (let i = 0; i < STREAMLINES; i++) {
        const t = { x: new Float32Array(TRAIL), y: new Float32Array(TRAIL), z: new Float32Array(TRAIL), s: new Float32Array(TRAIL) };
        seed(t, true);
        trails.push(t);
      }

      const step = (dt: number) => {
        for (const t of trails) {
          t.x.copyWithin(0, 1); t.y.copyWithin(0, 1); t.z.copyWithin(0, 1); t.s.copyWithin(0, 1);
          const h = TRAIL - 1;
          const [vx, vy, vz] = flowVelocity(t.x[h], t.y[h], t.z[h]);
          t.x[h] += vx * dt * 2.2; t.y[h] = Math.max(0.02, t.y[h] + vy * dt * 2.2); t.z[h] += vz * dt * 2.2;
          t.s[h] = Math.hypot(vx, vy, vz);
          if (t.x[h] > 7 || Math.abs(t.z[h]) > 4) seed(t, false);
        }
        let o = 0;
        for (const t of trails) {
          for (let j = 0; j < TRAIL - 1; j++) {
            const fade = j / (TRAIL - 1);
            const quick = Math.min(1, Math.max(0, (t.s[j] - 0.85) / 0.4));
            const upstream = Math.min(1, Math.max(0.18, (t.x[j] + 6) / 3.5)); // keep lines faint behind the hero text
            tmp.copy(slow).lerp(fast, quick).multiplyScalar((0.25 + 0.75 * fade) * upstream);
            for (const k of [j, j + 1]) {
              pos[o] = t.x[k]; pos[o + 1] = t.y[k]; pos[o + 2] = t.z[k];
              col[o] = tmp.r; col[o + 1] = tmp.g; col[o + 2] = tmp.b;
              o += 3;
            }
          }
        }
        geo.attributes.position.needsUpdate = true;
        geo.attributes.color.needsUpdate = true;
      };

      let yaw = -0.62, pitch = 0.32;
      const place = () => {
        const w = el.clientWidth, h = el.clientHeight, r = w < 768 ? 12 : 9.5;
        camera.aspect = w / h;
        camera.position.set(Math.sin(yaw) * Math.cos(pitch) * r, 0.5 + Math.sin(pitch) * r, Math.cos(yaw) * Math.cos(pitch) * r);
        camera.lookAt(0, 0.5, 0);
        // wide screens: car on the right of the text; narrow: car below the text
        if (w >= 768) camera.setViewOffset(w, h, -w * 0.24, 0, w, h);
        else camera.setViewOffset(w, h, 0, -h * 0.3, w, h);
        camera.updateProjectionMatrix();
      };
      const draw = () => renderer.render(scene, camera);

      let dragging = false, lx = 0, ly = 0;
      const cv = renderer.domElement;
      const down = (e: PointerEvent) => { dragging = true; lx = e.clientX; ly = e.clientY; cv.setPointerCapture(e.pointerId); };
      const move = (e: PointerEvent) => {
        if (!dragging) return;
        yaw -= (e.clientX - lx) * 0.006;
        pitch = Math.max(0.05, Math.min(1.2, pitch + (e.clientY - ly) * 0.004));
        lx = e.clientX; ly = e.clientY;
        place();
        if (reduce) draw();
      };
      const up = () => { dragging = false; };
      cv.addEventListener("pointerdown", down);
      cv.addEventListener("pointermove", move);
      cv.addEventListener("pointerup", up);

      const resize = () => { renderer.setSize(el.clientWidth, el.clientHeight, false); place(); draw(); };
      const ro = new ResizeObserver(resize);
      ro.observe(el);

      for (let i = 0; i < 260; i++) step(0.03); // start with the flow already developed
      resize();
      setLive(true);

      let raf = 0, last = performance.now(), visible = true;
      const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; });
      io.observe(el);
      const loop = (now: number) => {
        const dt = Math.min(0.05, (now - last) / 1000);
        last = now;
        if (visible) { step(dt); draw(); }
        raf = requestAnimationFrame(loop);
      };
      if (!reduce) raf = requestAnimationFrame(loop);

      cleanup = () => {
        cancelAnimationFrame(raf);
        ro.disconnect();
        io.disconnect();
        cv.removeEventListener("pointerdown", down);
        cv.removeEventListener("pointermove", move);
        cv.removeEventListener("pointerup", up);
        disposeTree(scene);
        renderer.dispose();
        cv.remove();
      };
    });

    return () => { cancelled = true; cleanup(); };
  }, [reduce]);

  return (
    <div className="absolute inset-0" aria-hidden="true">
      <div ref={host} className="absolute inset-0" />
      {live ? null : fallback}
    </div>
  );
}
