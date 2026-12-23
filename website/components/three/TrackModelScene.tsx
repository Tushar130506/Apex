"use client";

import { useEffect, useRef, useState } from "react";
import type * as THREE from "three";
import type { TrackModel } from "@/lib/data";
import { outlinePath, scenePoints, type ScenePoint } from "@/lib/trackModel";
import { canUseWebGL, useReducedMotion } from "./useReducedMotion";

type Three = typeof THREE;

/** Larger side of the plan view, in scene units. */
export const SIZE = 12;
/** Half the drawn road width, scene units: wider than the real 12 m so it reads at this size. */
const HALF_WIDTH = 0.11;
/** Road surface sits this far above the ground so flat circuits do not flicker into it. */
const LIFT = 0.05;

/** Sector colours from the site tokens: sodium, steel, verdict green. */
export const SECTOR_TOKENS = ["--sodium", "--steel", "--verdict-yes"] as const;
const SECTOR_FALLBACK = ["#f0b43c", "#4a7aa6", "#6fd3b8"];

/** Flat SVG plan of the circuit, coloured by sector: shown before WebGL starts and when it cannot. */
export function TrackModelOutline({ model }: { model: TrackModel }) {
  const box = 120;
  const d = outlinePath(model, box);
  const segs = d.slice(1, -1).split("L");
  const n = segs.length;
  const bounds = [...model.sectors, n];
  return (
    <svg viewBox={`0 0 ${box} ${box}`} className="absolute inset-0 m-auto h-[86%] w-[86%]" aria-hidden="true">
      <path d={d} fill="none" stroke="var(--kerb-line)" strokeWidth="3.5" strokeLinejoin="round" />
      {model.sectors.map((start, k) => {
        const part = segs.slice(start, bounds[k + 1] + 1);
        if (k === model.sectors.length - 1) part.push(segs[0]);
        return (
          <path
            key={k}
            d={"M" + part.join("L")}
            fill="none"
            stroke={`var(${SECTOR_TOKENS[k]})`}
            strokeWidth="1"
            strokeLinejoin="round"
          />
        );
      })}
    </svg>
  );
}

type BuildOptions = {
  exaggeration: number;
  /** Sector colours as CSS colours; defaults to the site palette. */
  colours?: string[];
  /** Makes the texture for a corner label; labels are skipped without it. */
  makeLabel?: (text: string) => THREE.Texture;
};

/** Plan-view unit normal (left of travel) at each point, from its neighbours. */
function normals(pts: ScenePoint[]) {
  const n = pts.length;
  return pts.map((_, i) => {
    const a = pts[(i - 1 + n) % n], b = pts[(i + 1) % n];
    const tx = b.x - a.x, tz = b.z - a.z, len = Math.hypot(tx, tz) || 1;
    return { x: tz / len, z: -tx / len };
  });
}

/**
 * The circuit as a three.js scene: a sector-coloured ribbon at true
 * (exaggerated) height, a faint wall down to its shadow on the ground,
 * edge lines, a start/finish bar and detected-corner pins.
 * `dispose()` frees every geometry, material and texture made here.
 */
export function buildTrackScene(T: Three, model: TrackModel, opts: BuildOptions) {
  const scene = new T.Scene();
  const bg = 0x0f161b;
  scene.fog = new T.Fog(bg, 22, 46);
  const camera = new T.PerspectiveCamera(36, 1, 0.1, 200);
  scene.add(new T.HemisphereLight(0xcfe3ff, 0x0b1014, 2.4));
  const sun = new T.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-6, 10, 6);
  scene.add(sun);
  scene.add(new T.GridHelper(36, 36, 0x1d2a33, 0x151f26));

  const pts = scenePoints(model, SIZE, opts.exaggeration).map((p) => ({ ...p, y: p.y + LIFT }));
  const nrm = normals(pts);
  const n = pts.length;
  const colours = (opts.colours ?? SECTOR_FALLBACK).map((c) => new T.Color(c));

  // ribbon, one mesh per sector so the colour changes cleanly at each boundary
  const bounds = [...model.sectors, n];
  model.sectors.forEach((start, k) => {
    const pos: number[] = [], idx: number[] = [];
    const end = bounds[k + 1];
    for (let j = 0, i = start; i <= end; i++, j++) {
      const p = pts[i % n], q = nrm[i % n];
      pos.push(p.x + q.x * HALF_WIDTH, p.y, p.z + q.z * HALF_WIDTH, p.x - q.x * HALF_WIDTH, p.y, p.z - q.z * HALF_WIDTH);
      if (i < end) idx.push(2 * j, 2 * j + 1, 2 * j + 2, 2 * j + 1, 2 * j + 3, 2 * j + 2);
    }
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
    g.setIndex(idx);
    g.computeVertexNormals();
    const c = colours[k % colours.length];
    scene.add(new T.Mesh(g, new T.MeshStandardMaterial({
      color: c, emissive: c, emissiveIntensity: 0.35, roughness: 0.7, side: T.DoubleSide,
    })));
  });

  // a faint wall from the road down to the ground, fading out, so height reads at a glance
  const wall: number[] = [], wallCol: number[] = [], wallIdx: number[] = [];
  const top = new T.Color(0x9aabb6), foot = new T.Color(bg);
  for (let i = 0; i <= n; i++) {
    const p = pts[i % n];
    wall.push(p.x, p.y - 0.01, p.z, p.x, 0, p.z);
    wallCol.push(top.r, top.g, top.b, foot.r, foot.g, foot.b);
    if (i < n) wallIdx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
  }
  const wg = new T.BufferGeometry();
  wg.setAttribute("position", new T.Float32BufferAttribute(wall, 3));
  wg.setAttribute("color", new T.Float32BufferAttribute(wallCol, 3));
  wg.setIndex(wallIdx);
  scene.add(new T.Mesh(wg, new T.MeshBasicMaterial({
    vertexColors: true, transparent: true, opacity: 0.28, side: T.DoubleSide, depthWrite: false,
  })));

  // shadow of the line on the ground, and the two road edges
  const line = (coords: number[], mat: THREE.LineBasicMaterial) => {
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(coords, 3));
    scene.add(new T.LineLoop(g, mat));
  };
  line(pts.flatMap((p) => [p.x, 0.004, p.z]), new T.LineBasicMaterial({ color: 0x2a3a46 }));
  const edge = new T.LineBasicMaterial({ color: 0xe8eef1, transparent: true, opacity: 0.45 });
  for (const side of [1, -1]) {
    line(pts.flatMap((p, i) => [p.x + nrm[i].x * HALF_WIDTH * side, p.y + 0.004, p.z + nrm[i].z * HALF_WIDTH * side]), edge);
  }

  // start/finish bar across the road at the first point
  {
    const p = pts[0], q = nrm[0], tx = -q.z, tz = q.x, w = HALF_WIDTH * 1.9, d = 0.045;
    const corners = [
      [p.x + q.x * w - tx * d, p.z + q.z * w - tz * d], [p.x - q.x * w - tx * d, p.z - q.z * w - tz * d],
      [p.x + q.x * w + tx * d, p.z + q.z * w + tz * d], [p.x - q.x * w + tx * d, p.z - q.z * w + tz * d],
    ];
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(corners.flatMap(([x, z]) => [x, p.y + 0.008, z]), 3));
    g.setIndex([0, 1, 2, 1, 3, 2]);
    scene.add(new T.Mesh(g, new T.MeshBasicMaterial({ color: 0xffffff, side: T.DoubleSide })));
  }

  // detected corners: a dot on the road and, with labels, a numbered pin above it
  const dotGeo = new T.SphereGeometry(0.06, 16, 10);
  const dotMat = new T.MeshBasicMaterial({ color: 0xe8eef1 });
  const stemMat = new T.LineBasicMaterial({ color: 0xe8eef1, transparent: true, opacity: 0.4 });
  const pin = 0.55;
  const labels: THREE.Sprite[] = [];
  for (const c of model.corners) {
    const p = pts[c.index % n];
    const dot = new T.Mesh(dotGeo, dotMat);
    dot.position.set(p.x, p.y + 0.02, p.z);
    scene.add(dot);
    if (!opts.makeLabel) continue;
    const sg = new T.BufferGeometry();
    sg.setAttribute("position", new T.Float32BufferAttribute([p.x, p.y, p.z, p.x, p.y + pin - 0.16, p.z], 3));
    scene.add(new T.Line(sg, stemMat));
    const sprite = new T.Sprite(new T.SpriteMaterial({ map: opts.makeLabel(String(c.n)), depthWrite: false }));
    sprite.position.set(p.x, p.y + pin, p.z);
    sprite.scale.setScalar(0.4);
    labels.push(sprite);
    scene.add(sprite);
  }

  const height = Math.max(...pts.map((p) => p.y));
  /** Plan radius around the centre: the model fits any turn of the view inside it. */
  const radius = Math.max(...pts.map((p) => Math.hypot(p.x, p.z)));

  const dispose = () => {
    scene.traverse((o) => {
      const m = o as THREE.Mesh;
      m.geometry?.dispose();
      const mats = Array.isArray(m.material) ? m.material : m.material ? [m.material] : [];
      for (const mat of mats) {
        (mat as THREE.MeshBasicMaterial).map?.dispose();
        mat.dispose();
      }
    });
  };

  return { scene, camera, height, radius, labels, dispose };
}

/** A round numbered badge for a corner pin, drawn on a canvas. */
function labelMaker(T: Three) {
  return (text: string) => {
    const s = 96, c = document.createElement("canvas");
    c.width = c.height = s;
    const g = c.getContext("2d");
    if (g) {
      g.fillStyle = "#e8eef1";
      g.beginPath();
      g.arc(s / 2, s / 2, s / 2 - 4, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = "#0f161b";
      g.font = `700 ${text.length > 1 ? 46 : 54}px system-ui, sans-serif`;
      g.textAlign = "center";
      g.textBaseline = "middle";
      g.fillText(text, s / 2, s / 2 + 3);
    }
    const t = new T.CanvasTexture(c);
    t.colorSpace = T.SRGBColorSpace;
    return t;
  };
}

type Props = { model: TrackModel; exaggeration: number };

/** The chosen circuit in 3D: drag to turn, pinch or ctrl+wheel to zoom, slow turn unless reduced motion. */
export default function TrackModelScene({ model, exaggeration }: Props) {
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

      const css = getComputedStyle(document.documentElement);
      const colours = SECTOR_TOKENS.map((t, i) => css.getPropertyValue(t).trim() || SECTOR_FALLBACK[i]);
      const built = buildTrackScene(T, model, { exaggeration, colours, makeLabel: labelMaker(T) });
      const { scene, camera } = built;
      const target = new T.Vector3(0, built.height / 2, 0);

      let yaw = 0.35, pitch = 0.62, zoom = 1, auto = !reduce;
      const place = () => {
        const w = el.clientWidth, h = el.clientHeight;
        // far enough that the whole plan circle fits across, whichever way it has turned
        const half = Math.atan(Math.tan((camera.fov * Math.PI) / 360) * (w / h));
        const r = (built.radius / Math.sin(half)) * 1.04 * zoom;
        for (const l of built.labels) l.scale.setScalar(w < 640 ? 0.62 : 0.42);
        camera.aspect = w / h;
        camera.position.set(
          Math.sin(yaw) * Math.cos(pitch) * r,
          target.y + Math.sin(pitch) * r,
          Math.cos(yaw) * Math.cos(pitch) * r,
        );
        camera.lookAt(target);
        camera.updateProjectionMatrix();
      };
      const draw = () => renderer.render(scene, camera);
      const setZoom = (z: number) => { zoom = Math.max(0.45, Math.min(1.6, z)); place(); draw(); };

      const cv = renderer.domElement;
      const touches = new Map<number, { x: number; y: number }>();
      let pinch = 0;
      const spread = () => {
        const [a, b] = [...touches.values()];
        return Math.hypot(a.x - b.x, a.y - b.y);
      };
      const down = (e: PointerEvent) => {
        auto = false;
        touches.set(e.pointerId, { x: e.clientX, y: e.clientY });
        if (touches.size === 2) pinch = spread();
        cv.setPointerCapture(e.pointerId);
      };
      const move = (e: PointerEvent) => {
        const prev = touches.get(e.pointerId);
        if (!prev) return;
        const next = { x: e.clientX, y: e.clientY };
        touches.set(e.pointerId, next);
        if (touches.size === 2) {
          const now = spread();
          if (pinch > 0 && now > 0) setZoom(zoom * (pinch / now));
          pinch = now;
          return;
        }
        yaw -= (next.x - prev.x) * 0.006;
        pitch = Math.max(0.12, Math.min(1.45, pitch + (next.y - prev.y) * 0.004));
        place();
        draw();
      };
      const up = (e: PointerEvent) => { touches.delete(e.pointerId); pinch = 0; };
      // plain wheel keeps scrolling the page; trackpad pinch and ctrl+wheel zoom
      const wheel = (e: WheelEvent) => {
        if (!e.ctrlKey && !e.metaKey) return;
        e.preventDefault();
        auto = false;
        setZoom(zoom * Math.exp(e.deltaY * 0.01));
      };
      cv.addEventListener("pointerdown", down);
      cv.addEventListener("pointermove", move);
      cv.addEventListener("pointerup", up);
      cv.addEventListener("pointercancel", up);
      cv.addEventListener("wheel", wheel, { passive: false });

      const resize = () => { renderer.setSize(el.clientWidth, el.clientHeight, false); place(); draw(); };
      const ro = new ResizeObserver(resize);
      ro.observe(el);
      resize();
      setLive(true);

      let raf = 0, last = performance.now(), visible = true;
      const io = new IntersectionObserver(([e]) => { visible = e.isIntersecting; });
      io.observe(el);
      const loop = (now: number) => {
        const dt = Math.min(0.05, (now - last) / 1000);
        last = now;
        if (visible && auto) { yaw += dt * 0.09; place(); draw(); }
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
        cv.removeEventListener("pointercancel", up);
        cv.removeEventListener("wheel", wheel);
        built.dispose();
        renderer.dispose();
        cv.remove();
      };
    });

    return () => { cancelled = true; cleanup(); setLive(false); };
  }, [model, exaggeration, reduce]);

  return <div ref={host} className="absolute inset-0" aria-hidden="true" data-live={live || undefined} />;
}
