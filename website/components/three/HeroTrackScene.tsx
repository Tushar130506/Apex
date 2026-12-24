"use client";

import { useRef } from "react";
import type { TrackModel } from "@/lib/data";
import { css, PALETTE } from "@/lib/palette";
import { buildTrackScene, frameCamera } from "./TrackModelScene";
import { useStage } from "./useStage";

type Props = {
  model: TrackModel;
  exaggeration: number;
  /** False holds the slow turn still (the pause control). */
  turning: boolean;
};

/** The hero circuit: ivory ribbon at true (exaggerated) height, turning slowly under a top light. */
export default function HeroTrackScene({ model, exaggeration, turning }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const live = useStage(
    host,
    (T) => {
      const built = buildTrackScene(T, model, {
        exaggeration,
        colours: [css(PALETTE.ink), css(PALETTE.medium), css(PALETTE.ink)],
      });
      const key = new T.SpotLight(PALETTE.sky, 40, 60, Math.PI / 5, 0.6, 1.4);
      key.position.set(0, 16, 4);
      built.scene.add(key);
      return {
        scene: built.scene,
        camera: built.camera,
        frame: (aspect, v) => {
          built.camera.aspect = aspect;
          frameCamera(T, built.camera, built, { yaw: v.yaw, pitch: v.pitch, zoom: 1 }, 0.98);
        },
        dispose: built.dispose,
      };
    },
    { view: { yaw: 2.2, pitch: 0.5 }, spin: turning ? 0.06 : 0, pitch: [0.2, 1.2], deps: [model, exaggeration, turning] },
  );
  return <div ref={host} className="absolute inset-0" aria-hidden="true" data-live={live || undefined} />;
}
