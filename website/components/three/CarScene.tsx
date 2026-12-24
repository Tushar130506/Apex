"use client";

import { useEffect, useRef } from "react";
import { css, PALETTE } from "@/lib/palette";
import { buildF1Car, type Compound } from "./f1car";
import { disposeTree, useStage } from "./useStage";

/** The car on a studio floor: drag to turn it; the stripes show `compound`. */
export default function CarScene({ compound }: { compound: Compound }) {
  const host = useRef<HTMLDivElement>(null);
  const setCompound = useRef<(c: Compound) => void>(() => {});
  const redraw = useRef<() => void>(() => {});

  const live = useStage(
    host,
    async (T, renderer) => {
      const { RoomEnvironment } = await import("three/examples/jsm/environments/RoomEnvironment.js");
      const scene = new T.Scene();
      const pmrem = new T.PMREMGenerator(renderer);
      const env = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
      scene.environment = env;
      scene.environmentIntensity = 0.55;

      const camera = new T.PerspectiveCamera(28, 1, 0.1, 100);
      scene.add(new T.HemisphereLight(PALETTE.sky, PALETTE.ground, 0.5));
      const key = new T.DirectionalLight(PALETTE.sky, 2.6);
      key.position.set(-3, 7, 4);
      key.castShadow = true;
      key.shadow.mapSize.set(2048, 2048);
      key.shadow.camera.left = -4; key.shadow.camera.right = 4;
      key.shadow.camera.top = 4; key.shadow.camera.bottom = -4;
      key.shadow.radius = 6;
      key.shadow.bias = -0.0004;
      scene.add(key);
      const rim = new T.DirectionalLight(PALETTE.sky, 1.2);
      rim.position.set(4, 3, -5);
      scene.add(rim);

      // a soft pool of light on the floor that fades into the stage, plus a shadow-only layer for the contact shadow
      const pool = document.createElement("canvas");
      pool.width = pool.height = 256;
      const g = pool.getContext("2d");
      if (g) {
        const grad = g.createRadialGradient(128, 128, 0, 128, 128, 128);
        grad.addColorStop(0, css(PALETTE.well));
        grad.addColorStop(0.55, css(PALETTE.paper));
        grad.addColorStop(1, css(PALETTE.stage));
        g.fillStyle = grad;
        g.fillRect(0, 0, 256, 256);
      }
      const poolTex = new T.CanvasTexture(pool);
      poolTex.colorSpace = T.SRGBColorSpace;
      const floor = new T.Mesh(new T.PlaneGeometry(16, 16), new T.MeshBasicMaterial({ map: poolTex, toneMapped: false }));
      floor.rotation.x = -Math.PI / 2;
      scene.add(floor);
      const shade = new T.Mesh(new T.PlaneGeometry(16, 16), new T.ShadowMaterial({ opacity: 0.55 }));
      shade.rotation.x = -Math.PI / 2;
      shade.position.y = 0.002;
      shade.receiveShadow = true;
      scene.add(shade);

      const { car, setCompound: set } = buildF1Car(T, compound);
      scene.add(car);
      setCompound.current = set;

      const target = new T.Vector3(0, 0.45, 0);
      return {
        scene,
        camera,
        frame: (aspect, v) => {
          camera.aspect = aspect;
          camera.updateProjectionMatrix();
          // pull back on narrow screens so the whole car (5.6 m) stays in frame
          const dist = 7.2 * Math.max(1, 1.5 / aspect);
          camera.position.set(
            target.x + Math.sin(v.yaw) * Math.cos(v.pitch) * dist,
            target.y + Math.sin(v.pitch) * dist,
            target.z + Math.cos(v.yaw) * Math.cos(v.pitch) * dist,
          );
          camera.lookAt(target);
        },
        dispose: () => {
          disposeTree(scene);
          env.dispose();
          poolTex.dispose();
          pmrem.dispose();
        },
      };
    },
    { view: { yaw: -0.75, pitch: 0.28 }, spin: 0, pitch: [0.06, 0.9], shadows: true, drawRef: redraw },
  );

  useEffect(() => {
    setCompound.current(compound);
    redraw.current();
  }, [compound, live]);

  return <div ref={host} className="absolute inset-0" aria-hidden="true" data-live={live || undefined} />;
}
