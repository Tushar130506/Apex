"use client";

import { useEffect, useRef } from "react";
import { PALETTE } from "@/lib/palette";
import { COMPOUND_COLOUR, tyre } from "./f1car";
import { disposeTree, useStage } from "./useStage";

const NEW_R = 0.36, WORN_R = 0.315, WIDTH = 0.4;

type Props = {
  /** Seconds a lap lost to wear now. */
  wear: number;
  /** The wear at which the tyre is drawn fully worn. */
  maxWear: number;
};

/**
 * A rear tyre turning on its axle. As the seconds lost to wear grow, the tread
 * is drawn thinner and its black goes grey. The thinning is a picture of the
 * measured time loss, not a measured rubber depth.
 */
export default function TyreScene({ wear, maxWear }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const setWear = useRef<(w: number) => void>(() => {});
  const redraw = useRef<() => void>(() => {});

  const live = useStage(
    host,
    async (T, renderer) => {
      const { RoomEnvironment } = await import("three/examples/jsm/environments/RoomEnvironment.js");
      const scene = new T.Scene();
      const pmrem = new T.PMREMGenerator(renderer);
      const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      scene.environment = env;
      scene.environmentIntensity = 0.4;
      const camera = new T.PerspectiveCamera(26, 1, 0.05, 20);
      const key = new T.DirectionalLight(PALETTE.sky, 2.2);
      key.position.set(-1.5, 2.5, 2);
      scene.add(key, new T.HemisphereLight(PALETTE.sky, PALETTE.ground, 0.4));

      const wheel = new T.Group();
      scene.add(wheel);
      const rubber = new T.MeshStandardMaterial({ color: PALETTE.rubber, roughness: 0.85 });
      const body = new T.Mesh(tyre(T, WIDTH, NEW_R), rubber);
      wheel.add(body);
      const stripe = new T.MeshStandardMaterial({ color: COMPOUND_COLOUR.medium, roughness: 0.6 });
      for (const face of [-1, 1]) {
        const ring = new T.Mesh(new T.TorusGeometry(0.29, 0.007, 8, 96), stripe);
        ring.position.z = face * (WIDTH / 2 + 0.002);
        wheel.add(ring);
      }
      const rim = new T.Mesh(
        new T.CylinderGeometry(0.235, 0.235, WIDTH * 0.9, 48, 1, true),
        new T.MeshStandardMaterial({ color: PALETTE.metal, roughness: 0.3, metalness: 0.9, side: T.DoubleSide }),
      );
      rim.rotation.x = Math.PI / 2;
      wheel.add(rim);
      const cover = new T.Mesh(new T.CircleGeometry(0.228, 48), new T.MeshStandardMaterial({ color: PALETTE.carbon, roughness: 0.5 }));
      cover.position.z = WIDTH * 0.45;
      wheel.add(cover);
      // a short white mark on the sidewall so the turning reads
      const mark = new T.Mesh(new T.PlaneGeometry(0.05, 0.016), new T.MeshBasicMaterial({ color: PALETTE.ink }));
      mark.position.set(0, 0.262, WIDTH / 2 + 0.004);
      wheel.add(mark);

      const fresh = new T.Color(PALETTE.rubber), worn = new T.Color(PALETTE.ruleStrong);
      setWear.current = (w: number) => {
        const f = Math.max(0, Math.min(1, w / maxWear));
        body.geometry.dispose();
        body.geometry = tyre(T, WIDTH, NEW_R - (NEW_R - WORN_R) * f);
        rubber.color.copy(fresh).lerp(worn, f * 0.8);
        rubber.roughness = 0.85 + 0.12 * f;
      };
      setWear.current(wear);

      const target = new T.Vector3(0, 0, 0);
      return {
        scene,
        camera,
        frame: (aspect, v) => {
          camera.aspect = aspect;
          camera.updateProjectionMatrix();
          const dist = 2.1 * Math.max(1, 1 / aspect);
          camera.position.set(Math.sin(v.yaw) * Math.cos(v.pitch) * dist, Math.sin(v.pitch) * dist, Math.cos(v.yaw) * Math.cos(v.pitch) * dist);
          camera.lookAt(target);
        },
        tick: (dt) => {
          wheel.rotation.z -= dt * 0.8;
          return true;
        },
        dispose: () => {
          disposeTree(scene);
          env.dispose();
          pmrem.dispose();
        },
      };
    },
    { view: { yaw: 0.55, pitch: 0.18 }, pitch: [-0.6, 0.9], drawRef: redraw, deps: [maxWear] },
  );

  useEffect(() => {
    setWear.current(wear);
    redraw.current();
  }, [wear, live]);

  return <div ref={host} className="absolute inset-0" aria-hidden="true" data-live={live || undefined} />;
}
