"use client";

import { useEffect, useRef, useState, type MutableRefObject, type RefObject } from "react";
import type * as THREE from "three";
import { PALETTE } from "@/lib/palette";
import { canUseWebGL, useReducedMotion } from "./useReducedMotion";

export type Three = typeof THREE;

/** What a scene hands back to the stage. */
export type StageScene = {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  /** Place the camera for this aspect ratio and view; called on resize and drag. */
  frame: (aspect: number, view: View) => void;
  /** Advance time-based motion; return true if the frame changed. */
  tick?: (dt: number, view: View) => boolean;
  /** Called with a pointer position in normalised device coordinates, or null when it leaves. */
  hover?: (ndc: { x: number; y: number } | null) => void;
  /** Called with the pointer position when the pointer goes down and up without dragging. */
  click?: (ndc: { x: number; y: number }) => void;
  dispose: () => void;
};

export type View = { yaw: number; pitch: number; spinning: boolean };

type Options = {
  /** Starting camera angles. */
  view?: { yaw: number; pitch: number };
  /** Radians a second of slow turn; 0 for none. Never runs under reduced motion. */
  spin?: number;
  /** Pitch limits for drag. */
  pitch?: [number, number];
  /** Shadows on (costs a little). */
  shadows?: boolean;
  /** Re-run setup when any of these change. */
  deps?: unknown[];
  /** Set to a function that redraws one frame, for changes made from outside (a prop). */
  drawRef?: MutableRefObject<() => void>;
};

/**
 * Mounts a three.js scene in `host`: renderer, resize, drag to turn, a slow
 * turn that stops on drag, off-screen and under reduced motion, and full
 * clean-up (the WebGL context is released at once). Returns true once drawn.
 */
export function useStage(
  host: RefObject<HTMLDivElement | null>,
  setup: (T: Three, renderer: THREE.WebGLRenderer) => StageScene | Promise<StageScene>,
  { view = { yaw: 0.5, pitch: 0.45 }, spin = 0, pitch = [0.08, 1.35], shadows = false, deps = [], drawRef }: Options = {},
): boolean {
  const reduce = useReducedMotion();
  const [live, setLive] = useState(false);
  const setupRef = useRef(setup);
  setupRef.current = setup;

  useEffect(() => {
    const el = host.current;
    if (!el || !canUseWebGL()) return;
    let cancelled = false;
    let cleanup = () => {};

    import("three").then(async (T) => {
      if (cancelled) return;
      const renderer = new T.WebGLRenderer({ antialias: true, alpha: false });
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(PALETTE.stage, 1);
      renderer.outputColorSpace = T.SRGBColorSpace;
      renderer.toneMapping = T.ACESFilmicToneMapping;
      renderer.toneMappingExposure = 1;
      if (shadows) {
        renderer.shadowMap.enabled = true;
        renderer.shadowMap.type = T.PCFSoftShadowMap;
      }
      const cv = renderer.domElement;
      cv.className = "block h-full w-full cursor-grab active:cursor-grabbing";
      el.appendChild(cv);

      const built = await setupRef.current(T, renderer);
      if (cancelled) {
        built.dispose();
        renderer.forceContextLoss();
        renderer.dispose();
        cv.remove();
        return;
      }
      const v: View = { yaw: view.yaw, pitch: view.pitch, spinning: spin > 0 && !reduce };
      const draw = () => renderer.render(built.scene, built.camera);
      const place = () => {
        const w = Math.max(1, el.clientWidth), h = Math.max(1, el.clientHeight);
        built.frame(w / h, v);
      };

      let drag: { x: number; y: number } | null = null;
      let start = { x: 0, y: 0 };
      const rect = () => cv.getBoundingClientRect();
      const ndcOf = (e: PointerEvent) => {
        const r = rect();
        return { x: ((e.clientX - r.left) / r.width) * 2 - 1, y: -((e.clientY - r.top) / r.height) * 2 + 1 };
      };
      const down = (e: PointerEvent) => {
        v.spinning = false;
        drag = { x: e.clientX, y: e.clientY };
        start = { x: e.clientX, y: e.clientY };
        cv.setPointerCapture(e.pointerId);
      };
      const move = (e: PointerEvent) => {
        if (built.hover && !drag) {
          built.hover(ndcOf(e));
          draw();
        }
        if (!drag) return;
        v.yaw -= (e.clientX - drag.x) * 0.006;
        v.pitch = Math.max(pitch[0], Math.min(pitch[1], v.pitch + (e.clientY - drag.y) * 0.004));
        drag = { x: e.clientX, y: e.clientY };
        place();
        draw();
      };
      const up = (e: PointerEvent) => {
        if (drag && built.click && Math.hypot(e.clientX - start.x, e.clientY - start.y) < 5) {
          built.click(ndcOf(e));
          draw();
        }
        drag = null;
      };
      const leave = () => { if (built.hover) { built.hover(null); draw(); } };
      cv.addEventListener("pointerdown", down);
      cv.addEventListener("pointermove", move);
      cv.addEventListener("pointerup", up);
      const cancel = () => { drag = null; };
      cv.addEventListener("pointercancel", cancel);
      cv.addEventListener("pointerleave", leave);

      if (drawRef) drawRef.current = draw;
      const resize = () => {
        renderer.setSize(el.clientWidth, el.clientHeight, false);
        place();
        draw();
      };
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
        if (visible) {
          let changed = false;
          if (v.spinning) { v.yaw += dt * spin; place(); changed = true; }
          if (built.tick && !reduce && built.tick(dt, v)) changed = true;
          if (changed) draw();
        }
        raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);

      cleanup = () => {
        cancelAnimationFrame(raf);
        ro.disconnect();
        io.disconnect();
        cv.removeEventListener("pointerdown", down);
        cv.removeEventListener("pointermove", move);
        cv.removeEventListener("pointerup", up);
        cv.removeEventListener("pointercancel", cancel);
        cv.removeEventListener("pointerleave", leave);
        if (drawRef) drawRef.current = () => {};
        built.dispose();
        renderer.forceContextLoss();
        renderer.dispose();
        cv.remove();
      };
    });

    return () => { cancelled = true; cleanup(); setLive(false); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [reduce, ...deps]);

  return live;
}

/** Frees every geometry and material under `root`. */
export function disposeTree(root: THREE.Object3D) {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mats = Array.isArray(m.material) ? m.material : m.material ? [m.material] : [];
    for (const mat of mats) mat.dispose();
  });
}
