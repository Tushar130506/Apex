"use client";

import dynamic from "next/dynamic";
import type { ReactNode } from "react";

const AirflowScene = dynamic(() => import("./AirflowScene"), { ssr: false });

/**
 * The hero's 3D airflow. Before scripts run (and wherever WebGL is missing)
 * the static `fallback` drawing stays on the right of the text.
 */
export default function HeroAirflow({ fallback }: { fallback: ReactNode }) {
  const still = (
    <div className="absolute inset-y-0 right-0 hidden w-[42%] items-center pr-8 md:flex">{fallback}</div>
  );
  return (
    <>
      {still}
      <AirflowScene fallback={null} />
      {/* a scrim so the text column reads cleanly over the streamlines */}
      <div aria-hidden="true" className="pointer-events-none absolute inset-y-0 left-0 w-full bg-gradient-to-r from-asphalt via-asphalt/80 to-transparent md:w-[60%]" />
    </>
  );
}
