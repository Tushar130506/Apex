"use client";

import { useEffect, useRef } from "react";
import type * as THREE from "three";
import type { RaceResult } from "@/lib/data";
import { css, PALETTE } from "@/lib/palette";
import { disposeTree, useStage, type Three } from "./useStage";

type Props = {
  races: RaceResult[];
  seasons: number[];
  /** The season lit at full strength; the others recede. */
  season: number;
  onHover: (race: RaceResult | null) => void;
  onPick: (season: number) => void;
};

const STEP_X = 1, STEP_Z = 1.7, TALL = 6, SIDE = 0.62;

/** Season name drawn on a canvas, for a sprite at the start of each row. */
function label(T: Three, text: string) {
  const c = document.createElement("canvas");
  c.width = 256; c.height = 96;
  const g = c.getContext("2d");
  if (g) {
    g.fillStyle = css(PALETTE.ink);
    g.font = "400 64px 'Hanken Grotesk', system-ui, sans-serif";
    g.textAlign = "right";
    g.textBaseline = "middle";
    g.fillText(text, 250, 50);
  }
  const t = new T.CanvasTexture(c);
  t.colorSpace = T.SRGBColorSpace;
  return t;
}

/**
 * Every race as a column: one row a season, one column a round. Height is
 * the probability APEX gave the eventual winner; a red cap marks a race
 * where its top pick won. Hover names the race; a click picks its season.
 */
export default function ResultsScene({ races, seasons, season, onHover, onPick }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const paint = useRef<(s: number) => void>(() => {});
  const redraw = useRef<() => void>(() => {});
  const handlers = useRef({ onHover, onPick });
  handlers.current = { onHover, onPick };

  const live = useStage(
    host,
    (T) => {
      const scene = new T.Scene();
      const camera = new T.PerspectiveCamera(30, 1, 0.1, 200);
      scene.add(new T.HemisphereLight(PALETTE.sky, PALETTE.ground, 0.9));
      const key = new T.DirectionalLight(PALETTE.sky, 1.8);
      key.position.set(-8, 14, 10);
      scene.add(key);

      const rounds = Math.max(...races.map((r) => r.round));
      const x = (round: number) => (round - (rounds + 1) / 2) * STEP_X;
      const z = (s: number) => (seasons.indexOf(s) - (seasons.length - 1) / 2) * STEP_Z;

      // base plate
      const width = rounds * STEP_X + 1.4, depth = seasons.length * STEP_Z + 0.6;
      const plate = new T.Mesh(new T.BoxGeometry(width, 0.08, depth), new T.MeshStandardMaterial({ color: PALETTE.raised, roughness: 0.9 }));
      plate.position.y = -0.04;
      scene.add(plate);

      const geo = new T.BoxGeometry(SIDE, 1, SIDE);
      geo.translate(0, 0.5, 0);
      const capGeo = new T.BoxGeometry(SIDE, 0.12, SIDE);
      const bars: { mesh: THREE.Mesh; cap?: THREE.Mesh; race: RaceResult }[] = [];
      for (const r of races) {
        const h = Math.max(0.04, r.winner_probability * TALL);
        const mesh = new T.Mesh(geo, new T.MeshStandardMaterial({ roughness: 0.5, metalness: 0.05 }));
        mesh.scale.y = h;
        mesh.position.set(x(r.round), 0, z(r.season));
        mesh.userData.race = r;
        scene.add(mesh);
        let cap: THREE.Mesh | undefined;
        if (r.correct) {
          cap = new T.Mesh(capGeo, new T.MeshStandardMaterial({ color: PALETTE.soft, roughness: 0.4, emissive: PALETTE.soft, emissiveIntensity: 0.15 }));
          cap.position.set(x(r.round), h + 0.06, z(r.season));
          scene.add(cap);
        }
        bars.push({ mesh, cap, race: r });
      }
      const sprites: THREE.Sprite[] = [];
      for (const s of seasons) {
        const sp = new T.Sprite(new T.SpriteMaterial({ map: label(T, String(s)), depthWrite: false, depthTest: false, transparent: true }));
        sp.renderOrder = 10;
        sp.center.set(1, 0.5);
        sp.scale.set(2.4, 0.9, 1);
        sp.position.set(x(1) - 0.8, 0.1, z(s));
        sp.userData.season = s;
        sprites.push(sp);
        scene.add(sp);
      }

      let lit = season;
      let hovered: RaceResult | null = null;
      const colour = new T.Color();
      paint.current = (s: number) => {
        lit = s;
        for (const b of bars) {
          const on = b.race.season === s;
          const base = b.race.correct ? PALETTE.ink : PALETTE.muted;
          colour.setHex(on ? base : b.race.correct ? PALETTE.ruleStrong : PALETTE.rule);
          if (b.race === hovered) colour.setHex(PALETTE.medium);
          const m = b.mesh.material as THREE.MeshStandardMaterial;
          m.color.copy(colour);
          // seasons not in view turn translucent, so a back row stays visible through the front ones
          m.transparent = !on;
          m.opacity = on ? 1 : 0.32;
          m.depthWrite = on;
          // the red cap only on the season in view, so red stays a rare signal
          if (b.cap) b.cap.visible = on;
        }
        for (const sp of sprites) sp.material.opacity = sp.userData.season === s ? 1 : 0.4;
      };
      paint.current(season);

      const ray = new T.Raycaster();
      const pointer = new T.Vector2();
      const pick = (ndc: { x: number; y: number }): RaceResult | null => {
        pointer.set(ndc.x, ndc.y);
        ray.setFromCamera(pointer, camera);
        const hit = ray.intersectObjects(bars.map((b) => b.mesh), false)[0];
        return (hit?.object.userData.race as RaceResult) ?? null;
      };

      const target = new T.Vector3(-0.8, 1.4, 0);
      return {
        scene,
        camera,
        frame: (aspect, v) => {
          camera.aspect = aspect;
          camera.updateProjectionMatrix();
          const dist = 36 * Math.max(1, 1.9 / aspect);
          camera.position.set(
            Math.sin(v.yaw) * Math.cos(v.pitch) * dist,
            target.y + Math.sin(v.pitch) * dist,
            Math.cos(v.yaw) * Math.cos(v.pitch) * dist,
          );
          camera.lookAt(target);
        },
        hover: (ndc) => {
          const r = ndc ? pick(ndc) : null;
          if (r === hovered) return;
          hovered = r;
          paint.current(lit);
          handlers.current.onHover(r);
        },
        click: (ndc) => {
          const r = pick(ndc);
          if (r) handlers.current.onPick(r.season);
        },
        dispose: () => {
          for (const sp of sprites) sp.material.map?.dispose();
          disposeTree(scene);
        },
      };
    },
    { view: { yaw: 0.22, pitch: 0.62 }, pitch: [0.15, 1.3], drawRef: redraw, deps: [races, seasons] },
  );

  useEffect(() => {
    paint.current(season);
    redraw.current();
  }, [season, live]);

  return <div ref={host} className="absolute inset-0" aria-hidden="true" data-live={live || undefined} />;
}
