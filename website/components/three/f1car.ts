import type * as THREE from "three";
import { PALETTE } from "@/lib/palette";

type Three = typeof THREE;

/** A cross-section of a lofted body: centre x, half-width, half-height, centre height, and side offset. */
type Section = { x: number; w: number; h: number; y: number; z?: number };

export type Compound = "soft" | "medium" | "hard";

export const COMPOUND_COLOUR: Record<Compound, number> = {
  soft: PALETTE.soft,
  medium: PALETTE.medium,
  hard: PALETTE.hard,
};

/** Wheel centres, metres: x along the car (front negative), z across. */
export const WHEELS = [
  { x: -1.72, z: -0.8, front: true },
  { x: -1.72, z: 0.8, front: true },
  { x: 1.72, z: -0.82, front: false },
  { x: 1.72, z: 0.82, front: false },
];
const R = 0.36; // 18-inch wheel with tyre, radius in metres

/**
 * A smooth body lofted through superellipse cross-sections (exponent `n`:
 * 2 is an ellipse, higher is squarer). Rings are joined in order and both
 * ends are capped.
 */
function loft(T: Three, sections: Section[], n = 2.6, seg = 28): THREE.BufferGeometry {
  const pos: number[] = [];
  const idx: number[] = [];
  const e = 2 / n;
  for (const s of sections) {
    for (let k = 0; k < seg; k++) {
      const a = (k / seg) * Math.PI * 2;
      const c = Math.cos(a), si = Math.sin(a);
      const zz = Math.sign(c) * Math.abs(c) ** e * s.w;
      const yy = Math.sign(si) * Math.abs(si) ** e * s.h;
      pos.push(s.x, s.y + yy, (s.z ?? 0) + zz);
    }
  }
  for (let i = 0; i < sections.length - 1; i++) {
    for (let k = 0; k < seg; k++) {
      const a = i * seg + k, b = i * seg + ((k + 1) % seg), c = a + seg, d = b + seg;
      idx.push(a, c, b, b, c, d);
    }
  }
  // caps: a centre point fanned to each end ring
  for (const [ring, flip] of [[0, true], [sections.length - 1, false]] as const) {
    const s = sections[ring];
    const centre = pos.length / 3;
    pos.push(s.x, s.y, s.z ?? 0);
    for (let k = 0; k < seg; k++) {
      const a = ring * seg + k, b = ring * seg + ((k + 1) % seg);
      if (flip) idx.push(centre, a, b);
      else idx.push(centre, b, a);
    }
  }
  const g = new T.BufferGeometry();
  g.setAttribute("position", new T.Float32BufferAttribute(pos, 3));
  g.setIndex(idx);
  g.computeVertexNormals();
  return g;
}

/** A wing element: a cambered aerofoil of chord `c` drawn in x/y, extruded across `span` in z. */
function aerofoil(T: Three, c: number, t: number, span: number, camber = 0.06): THREE.BufferGeometry {
  const s = new T.Shape();
  const N = 18;
  const upper: [number, number][] = [], lower: [number, number][] = [];
  for (let i = 0; i <= N; i++) {
    const u = i / N;
    const thick = 5 * t * (0.2969 * Math.sqrt(u) - 0.126 * u - 0.3516 * u * u + 0.2843 * u ** 3 - 0.1036 * u ** 4);
    const mean = camber * 4 * u * (1 - u);
    upper.push([u * c, (mean + thick) * c]);
    lower.push([u * c, (mean - thick) * c]);
  }
  s.moveTo(...upper[0]);
  for (const p of upper.slice(1)) s.lineTo(...p);
  for (const p of lower.reverse()) s.lineTo(...p);
  const g = new T.ExtrudeGeometry(s, { depth: span, bevelEnabled: false, curveSegments: 4 });
  g.translate(0, 0, -span / 2);
  return g;
}

/** A flat plate from a closed outline in x/y, `t` thick, centred on z. */
function plate(T: Three, pts: [number, number][], t: number): THREE.BufferGeometry {
  const s = new T.Shape(pts.map(([x, y]) => new T.Vector2(x, y)));
  const g = new T.ExtrudeGeometry(s, { depth: t, bevelEnabled: false });
  g.translate(0, 0, -t / 2);
  return g;
}

/** A tyre turned from a rounded cross-section, axle along z; `outer` is the tread radius. */
export function tyre(T: Three, width: number, outer = R): THREE.BufferGeometry {
  const inner = 0.235, hw = width / 2, sh = 0.05;
  const prof: THREE.Vector2[] = [];
  const arc = (cx: number, cy: number, r: number, a0: number, a1: number) => {
    for (let i = 0; i <= 6; i++) {
      const a = a0 + ((a1 - a0) * i) / 6;
      prof.push(new T.Vector2(cx + Math.cos(a) * r, cy + Math.sin(a) * r));
    }
  };
  prof.push(new T.Vector2(inner, -hw * 0.92));
  arc(outer - sh, -hw + sh, sh, -Math.PI / 2, 0);
  arc(outer - sh, hw - sh, sh, 0, Math.PI / 2);
  prof.push(new T.Vector2(inner, hw * 0.92));
  const g = new T.LatheGeometry(prof, 64);
  g.rotateX(Math.PI / 2);
  return g;
}

/**
 * A generic 2026-style single-seater, about 5.6 m long, no team livery:
 * lofted chassis, sidepods and engine cover, aerofoil wings, halo,
 * suspension and turned tyres with a compound stripe. The car sits on y = 0.
 * `setCompound` recolours the stripes.
 */
export function buildF1Car(T: Three, compound: Compound = "medium") {
  const car = new T.Group();
  const paint = new T.MeshPhysicalMaterial({ color: PALETTE.ink, roughness: 0.32, metalness: 0.05, clearcoat: 1, clearcoatRoughness: 0.12 });
  const carbon = new T.MeshPhysicalMaterial({ color: PALETTE.carbon, roughness: 0.55, metalness: 0.05, clearcoat: 0.5, clearcoatRoughness: 0.35 });
  const rubber = new T.MeshStandardMaterial({ color: PALETTE.rubber, roughness: 0.88, metalness: 0 });
  const metal = new T.MeshStandardMaterial({ color: PALETTE.metal, roughness: 0.3, metalness: 0.9 });
  const visor = new T.MeshPhysicalMaterial({ color: PALETTE.visor, roughness: 0.05, metalness: 0.5, clearcoat: 1 });
  const stripe = new T.MeshStandardMaterial({ color: COMPOUND_COLOUR[compound], roughness: 0.6 });
  const rain = new T.MeshStandardMaterial({ color: PALETTE.soft, emissive: PALETTE.soft, emissiveIntensity: 1.4 });

  const add = (g: THREE.BufferGeometry, m: THREE.Material, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0) => {
    const mesh = new T.Mesh(g, m);
    mesh.position.set(x, y, z);
    mesh.rotation.set(rx, ry, rz);
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    car.add(mesh);
    return mesh;
  };

  // chassis and nose: one loft from the nose tip back to the gearbox
  add(loft(T, [
    { x: -2.62, w: 0.05, h: 0.035, y: 0.19 },
    { x: -2.4, w: 0.1, h: 0.065, y: 0.22 },
    { x: -2.0, w: 0.14, h: 0.1, y: 0.28 },
    { x: -1.5, w: 0.18, h: 0.13, y: 0.34 },
    { x: -1.0, w: 0.22, h: 0.17, y: 0.4 },
    { x: -0.55, w: 0.27, h: 0.21, y: 0.44 },
    { x: -0.1, w: 0.29, h: 0.23, y: 0.46 },
    { x: 0.35, w: 0.28, h: 0.24, y: 0.47 },
    { x: 0.85, w: 0.23, h: 0.22, y: 0.45 },
    { x: 1.35, w: 0.16, h: 0.18, y: 0.4 },
    { x: 1.85, w: 0.1, h: 0.13, y: 0.35 },
    { x: 2.15, w: 0.06, h: 0.08, y: 0.31 },
  ], 2.8), paint);

  // cockpit opening, driver's helmet and visor
  add(loft(T, [
    { x: -0.62, w: 0.02, h: 0.01, y: 0.66 },
    { x: -0.5, w: 0.17, h: 0.03, y: 0.665 },
    { x: -0.05, w: 0.2, h: 0.035, y: 0.69 },
    { x: 0.2, w: 0.16, h: 0.03, y: 0.7 },
    { x: 0.3, w: 0.02, h: 0.01, y: 0.7 },
  ], 2.2), carbon);
  add(new T.SphereGeometry(0.135, 32, 20), paint, -0.12, 0.76, 0);
  add(new T.SphereGeometry(0.137, 32, 20, Math.PI * 0.8, Math.PI * 0.4, Math.PI * 0.38, Math.PI * 0.16), visor, -0.12, 0.76, 0);

  // engine cover with airbox and the shark fin
  add(loft(T, [
    { x: 0.05, w: 0.08, h: 0.05, y: 0.72 },
    { x: 0.22, w: 0.13, h: 0.15, y: 0.78 },
    { x: 0.6, w: 0.12, h: 0.14, y: 0.74 },
    { x: 1.1, w: 0.08, h: 0.1, y: 0.63 },
    { x: 1.65, w: 0.04, h: 0.05, y: 0.48 },
  ], 2.4), paint);
  add(loft(T, [
    { x: 0.04, w: 0.06, h: 0.06, y: 0.84 },
    { x: 0.08, w: 0.065, h: 0.065, y: 0.84 },
  ], 2.2), carbon); // airbox intake
  add(plate(T, [[0.5, 0.86], [1.9, 0.62], [2.0, 0.6], [1.95, 0.52], [0.6, 0.72]], 0.012), paint);

  // sidepods, each with a dark inlet face
  for (const side of [-1, 1]) {
    add(loft(T, [
      { x: -0.42, w: 0.15, h: 0.13, y: 0.34, z: side * 0.47 },
      { x: -0.3, w: 0.19, h: 0.15, y: 0.34, z: side * 0.5 },
      { x: 0.2, w: 0.19, h: 0.14, y: 0.33, z: side * 0.51 },
      { x: 0.75, w: 0.14, h: 0.1, y: 0.28, z: side * 0.45 },
      { x: 1.25, w: 0.08, h: 0.06, y: 0.21, z: side * 0.36 },
      { x: 1.55, w: 0.03, h: 0.03, y: 0.17, z: side * 0.3 },
    ], 3.2), paint);
    add(loft(T, [
      { x: -0.425, w: 0.13, h: 0.11, y: 0.34, z: side * 0.47 },
      { x: -0.43, w: 0.13, h: 0.11, y: 0.34, z: side * 0.47 },
    ], 3.2), carbon);
    // mirror on a stalk
    add(new T.BoxGeometry(0.06, 0.06, 0.15), paint, -0.42, 0.66, side * 0.42);
    add(new T.CylinderGeometry(0.008, 0.008, 0.18), carbon, -0.4, 0.6, side * 0.36, side * 0.6);
  }

  // floor: a thin plate traced from above, with the diffuser rising at the back
  {
    const half: [number, number][] = [[-1.55, 0.32], [-1.0, 0.55], [-0.5, 0.78], [1.2, 0.78], [1.5, 0.6], [2.1, 0.5]];
    const pts = [...half, ...[...half].reverse().map(([x, z]) => [x, -z] as [number, number])];
    const s = new T.Shape(pts.map(([x, z]) => new T.Vector2(x, z)));
    const g = new T.ExtrudeGeometry(s, { depth: 0.025, bevelEnabled: false });
    g.rotateX(Math.PI / 2);
    add(g, carbon, 0, 0.085, 0);
    add(plate(T, [[1.6, 0.06], [2.25, 0.06], [2.25, 0.28], [1.6, 0.1]], 1.0), carbon);
  }

  // front wing: three elements and endplates
  [[-2.62, 0.075, 0.32, 0.06], [-2.42, 0.115, 0.22, 0.22], [-2.27, 0.17, 0.16, 0.42]].forEach(([x, y, c, a]) => {
    add(aerofoil(T, c, 0.1, 1.62), carbon, x, y, 0, 0, 0, -a);
  });
  for (const side of [-1, 1]) {
    add(plate(T, [[-2.7, 0.05], [-2.2, 0.05], [-2.16, 0.2], [-2.5, 0.18], [-2.7, 0.1]], 0.012), carbon, 0, 0, side * 0.82);
  }

  // rear wing: main plane and flap on endplates, beam wing below, swan-neck pylon
  add(aerofoil(T, 0.36, 0.11, 1.0), carbon, 2.2, 0.84, 0, 0, 0, -0.1);
  add(aerofoil(T, 0.22, 0.1, 1.0), carbon, 2.42, 0.93, 0, 0, 0, -0.45);
  add(aerofoil(T, 0.2, 0.1, 0.9), carbon, 2.15, 0.42, 0, 0, 0, -0.15);
  for (const side of [-1, 1]) {
    add(plate(T, [[2.12, 0.34], [2.62, 0.4], [2.66, 1.0], [2.14, 0.97]], 0.014), carbon, 0, 0, side * 0.5);
  }
  add(plate(T, [[1.9, 0.5], [2.05, 0.5], [2.35, 0.9], [2.25, 0.92]], 0.03), carbon);
  add(new T.BoxGeometry(0.03, 0.05, 0.08), rain, 2.18, 0.3, 0);

  // halo: a titanium hoop and its centre pillar
  {
    const hoop = new T.CatmullRomCurve3([
      new T.Vector3(0.28, 0.66, -0.27), new T.Vector3(0.05, 0.8, -0.28), new T.Vector3(-0.3, 0.85, -0.2),
      new T.Vector3(-0.5, 0.84, 0), new T.Vector3(-0.3, 0.85, 0.2), new T.Vector3(0.05, 0.8, 0.28), new T.Vector3(0.28, 0.66, 0.27),
    ]);
    add(new T.TubeGeometry(hoop, 64, 0.024, 12, false), carbon);
    const pillar = new T.CatmullRomCurve3([new T.Vector3(-0.5, 0.84, 0), new T.Vector3(-0.58, 0.74, 0), new T.Vector3(-0.62, 0.62, 0)]);
    add(new T.TubeGeometry(pillar, 16, 0.022, 10, false), carbon);
  }

  // wheels: tyre, compound stripe on each sidewall, rim, wheel cover, and the wishbones to the chassis
  const strut = (a: THREE.Vector3, b: THREE.Vector3, r = 0.012) => {
    const d = new T.Vector3().subVectors(b, a);
    const m = add(new T.CylinderGeometry(r, r, d.length(), 8), carbon);
    m.position.copy(a).addScaledVector(d, 0.5);
    m.quaternion.setFromUnitVectors(new T.Vector3(0, 1, 0), d.normalize());
  };
  for (const w of WHEELS) {
    const width = w.front ? 0.32 : 0.4;
    add(tyre(T, width), rubber, w.x, R, w.z);
    for (const face of [-1, 1]) {
      add(new T.TorusGeometry(0.3, 0.007, 8, 72), stripe, w.x, R, w.z + face * (width / 2 + 0.002));
    }
    add(new T.CylinderGeometry(0.235, 0.235, width * 0.9, 40, 1, true), metal, w.x, R, w.z, Math.PI / 2);
    const out = Math.sign(w.z);
    add(new T.CylinderGeometry(0.225, 0.225, 0.01, 40), carbon, w.x, R, w.z + out * width * 0.44, Math.PI / 2);
    const hub = new T.Vector3(w.x, R, w.z - out * width * 0.3);
    const inX = w.front ? 0.22 : 0.18, inZ = out * (w.front ? 0.2 : 0.22);
    strut(new T.Vector3(w.x - inX, 0.46, inZ), hub.clone().setY(R + 0.12));
    strut(new T.Vector3(w.x + inX, 0.46, inZ), hub.clone().setY(R + 0.12));
    strut(new T.Vector3(w.x - inX, 0.26, inZ), hub.clone().setY(R - 0.12));
    strut(new T.Vector3(w.x + inX, 0.26, inZ), hub.clone().setY(R - 0.12));
  }

  return {
    car,
    setCompound(c: Compound) {
      stripe.color.setHex(COMPOUND_COLOUR[c]);
    },
  };
}
