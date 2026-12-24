"use client";

import { useEffect, useRef, useState } from "react";
import type * as THREE from "three";
import type { TrackModel } from "@/lib/data";
import { SECTOR_FALLBACK, scenePoints, type ScenePoint } from "@/lib/trackModel";
import { PALETTE, css } from "@/lib/palette";
import { canUseWebGL, useReducedMotion } from "./useReducedMotion";

type Three = typeof THREE;

/** Larger side of the plan view, in scene units. */
export const SIZE = 12;
/** Half the drawn road width, scene units: wider than the real 12 m so it reads at this size. */
const HALF_WIDTH = 0.11;
/** Road surface sits this far above the ground so flat circuits do not flicker into it. */
const LIFT = 0.05;
/** Corner badge stem height, and the extra lift for a corner so near the start/finish bar that its badge would hide it. */
const PIN = 0.55, PIN_NEAR_START = 0.6, NEAR_START = 1.4;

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
  const bg = PALETTE.stage;
  scene.fog = new T.Fog(bg, 22, 46);
  const camera = new T.PerspectiveCamera(36, 1, 0.1, 200);
  scene.add(new T.HemisphereLight(PALETTE.sky, PALETTE.ground, 2.2));
  const sun = new T.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-6, 10, 6);
  scene.add(sun);
  scene.add(new T.GridHelper(36, 36, PALETTE.rule, PALETTE.raised));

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
  const top = new T.Color(PALETTE.muted), foot = new T.Color(bg);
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
  line(pts.flatMap((p) => [p.x, 0.004, p.z]), new T.LineBasicMaterial({ color: PALETTE.rule }));
  const edge = new T.LineBasicMaterial({ color: PALETTE.ink, transparent: true, opacity: 0.45 });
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
    scene.add(new T.Mesh(g, new T.MeshBasicMaterial({ color: PALETTE.ink, side: T.DoubleSide })));
  }

  // detected corners: a dot on the road and, with labels, a numbered badge on a stem above it.
  // Badges keep one size on screen (scaled in frameCamera's caller), so far corners stay readable.
  const dotGeo = new T.SphereGeometry(0.06, 16, 10);
  const dotMat = new T.MeshBasicMaterial({ color: PALETTE.ink });
  const stemMat = new T.LineBasicMaterial({ color: PALETTE.ink, transparent: true, opacity: 0.4 });
  const labels: THREE.Sprite[] = [];
  let pinTop = 0;
  for (const c of model.corners) {
    const p = pts[c.index % n];
    const dot = new T.Mesh(dotGeo, dotMat);
    dot.position.set(p.x, p.y + 0.02, p.z);
    scene.add(dot);
    if (!opts.makeLabel) continue;
    const pin = PIN + (Math.hypot(p.x - pts[0].x, p.z - pts[0].z) < NEAR_START ? PIN_NEAR_START : 0);
    pinTop = Math.max(pinTop, p.y + pin);
    const sg = new T.BufferGeometry();
    sg.setAttribute("position", new T.Float32BufferAttribute([p.x, p.y, p.z, p.x, p.y + pin, p.z], 3));
    scene.add(new T.Line(sg, stemMat));
    const sprite = new T.Sprite(new T.SpriteMaterial({
      map: opts.makeLabel(String(c.n)), depthWrite: false, sizeAttenuation: false,
    }));
    sprite.center.set(0.5, 0); // the badge sits on top of its stem
    sprite.position.set(p.x, p.y + pin, p.z);
    sprite.scale.setScalar(0.04);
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

  /** Top of the drawing: the highest road point or badge, plus room for the badge itself. */
  const drawnTop = Math.max(height, pinTop) + (labels.length ? 0.3 : 0);
  return { scene, camera, height, top: drawnTop, radius, labels, dispose };
}

type View = { yaw: number; pitch: number; zoom: number };

/**
 * Point the camera at the model from `yaw`/`pitch` so it fills the view,
 * centred. It fits the plan circle (at ground and at the model's top) rather
 * than the track itself, so the framing holds still as the model turns.
 * `zoom` < 1 moves in. Sets `camera.position`, orientation and projection.
 */
export function frameCamera(
  T: Three,
  camera: THREE.PerspectiveCamera,
  model: { radius: number; height: number; top?: number },
  { yaw, pitch, zoom }: View,
  fill = 0.94,
) {
  camera.updateProjectionMatrix();
  const tanV = Math.tan((camera.fov * Math.PI) / 360), tanH = tanV * camera.aspect;
  const dir = new T.Vector3(Math.sin(yaw) * Math.cos(pitch), Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch));
  const ring: THREE.Vector3[] = [];
  for (let k = 0; k < 48; k++) {
    const a = (k / 48) * Math.PI * 2;
    for (const y of [0, model.top ?? model.height]) ring.push(new T.Vector3(Math.cos(a) * model.radius, y, Math.sin(a) * model.radius));
  }
  const target = new T.Vector3(0, model.height / 2, 0);
  let dist = (model.radius / Math.sin(Math.atan(tanH))) * 1.04;
  const right = new T.Vector3(), up = new T.Vector3(), v = new T.Vector3();
  const aim = (d: number) => {
    camera.position.copy(target).addScaledVector(dir, d);
    camera.lookAt(target);
    camera.updateMatrixWorld();
  };
  // a few rounds of: centre the ring's on-screen box, then scale the distance so it fills the view
  for (let round = 0; round < 6; round++) {
    aim(dist);
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const p of ring) {
      v.copy(p).applyMatrix4(camera.matrixWorldInverse);
      const sx = v.x / -v.z / tanH, sy = v.y / -v.z / tanV;
      x0 = Math.min(x0, sx); x1 = Math.max(x1, sx); y0 = Math.min(y0, sy); y1 = Math.max(y1, sy);
    }
    right.setFromMatrixColumn(camera.matrixWorld, 0);
    up.setFromMatrixColumn(camera.matrixWorld, 1);
    target.addScaledVector(right, ((x0 + x1) / 2) * tanH * dist).addScaledVector(up, ((y0 + y1) / 2) * tanV * dist);
    dist *= Math.max(x1 - x0, y1 - y0) / 2 / fill;
  }
  aim(dist * zoom);
}

/** A round numbered badge for a corner pin, drawn on a canvas. */
function labelMaker(T: Three) {
  return (text: string) => {
    const s = 96, c = document.createElement("canvas");
    c.width = c.height = s;
    const g = c.getContext("2d");
    if (g) {
      g.fillStyle = css(PALETTE.ink);
      g.beginPath();
      g.arc(s / 2, s / 2, s / 2 - 4, 0, Math.PI * 2);
      g.fill();
      g.fillStyle = css(PALETTE.stage);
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

type Props = {
  model: TrackModel;
  exaggeration: number;
  /** Told true once the 3D model is drawn, false when it goes away. */
  onLive?: (live: boolean) => void;
};

/** Corner badge size on screen, CSS pixels. */
const BADGE_PX = { phone: 22, wide: 24 };

/** The chosen circuit in 3D: drag to turn, pinch or ctrl+wheel to zoom, slow turn unless reduced motion. */
export default function TrackModelScene({ model, exaggeration, onLive }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const [live, setLive] = useState(false);
  const onLiveRef = useRef(onLive);
  onLiveRef.current = onLive;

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

      // three.js cannot parse the OKLCH tokens, so the scene takes their sRGB twins
      const colours = SECTOR_FALLBACK;
      const built = buildTrackScene(T, model, { exaggeration, colours, makeLabel: labelMaker(T) });
      const { scene, camera } = built;

      let yaw = 0.35, pitch = 0.62, zoom = 1, auto = !reduce;
      const place = () => {
        const w = el.clientWidth, h = el.clientHeight;
        camera.aspect = w / h;
        frameCamera(T, camera, built, { yaw, pitch, zoom });
        const badge = ((w < 640 ? BADGE_PX.phone : BADGE_PX.wide) / h) * 2 * Math.tan((camera.fov * Math.PI) / 360);
        for (const l of built.labels) l.scale.setScalar(badge);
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
      onLiveRef.current?.(true);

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
        // free the context now, not at garbage collection: switching tracks quickly would pile them up
        renderer.forceContextLoss();
        renderer.dispose();
        cv.remove();
      };
    });

    return () => { cancelled = true; cleanup(); setLive(false); onLiveRef.current?.(false); };
  }, [model, exaggeration, reduce]);

  return <div ref={host} className="absolute inset-0" aria-hidden="true" data-live={live || undefined} />;
}
