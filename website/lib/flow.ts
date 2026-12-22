/**
 * Ideal (potential) flow around a generic single-seater, for the hero's
 * streamlines. Not CFD: a uniform stream, a source at the nose and a sink at the
 * tail (an elongated closed body), mirrored under the ground so air cannot pass
 * through it, plus swirl shed from the rear-wing tips. Car length ~4.4 units,
 * nose towards -x, ground at y = 0, free stream +x at speed 1.
 */
const BODY_Y = 0.42;
const STRENGTH = 0.55;
const NOSE_X = -2.0;
const TAIL_X = 1.9;
const SQUASH_Z = 1.4; // the body is narrower than it is long

const CHARGES: [number, number, number][] = [
  [NOSE_X, BODY_Y, STRENGTH],
  [TAIL_X, BODY_Y, -STRENGTH],
  [NOSE_X, -BODY_Y, STRENGTH], // ground images
  [TAIL_X, -BODY_Y, -STRENGTH],
];

const WING_X = 1.6;
const WING_Y = 0.95;
const TIP_Z = 0.52;

export function flowVelocity(x: number, y: number, z: number): [number, number, number] {
  let vx = 1, vy = 0, vz = 0;
  for (const [cx, cy, m] of CHARGES) {
    const dx = x - cx, dy = y - cy, dz = z * SQUASH_Z;
    const r2 = dx * dx + dy * dy + dz * dz + 0.02;
    const k = m / (4 * Math.PI * r2 * Math.sqrt(r2));
    vx += k * dx; vy += k * dy; vz += k * dz;
  }
  if (x > WING_X) {
    const decay = Math.exp(-(x - WING_X) * 0.25);
    // a vortex at each tip and its mirror image under the ground (opposite sense)
    for (const [tz, sense] of [[TIP_Z, 1], [-TIP_Z, -1]] as const) {
      for (const [ty, s] of [[WING_Y, 1], [-WING_Y, -1]] as const) {
        const dy = y - ty, dz = z - tz, r2 = dy * dy + dz * dz + 0.04;
        const g = (0.12 * sense * s * decay) / r2;
        vy += -g * dz; vz += g * dy;
      }
    }
  }
  return [vx, vy, vz];
}
