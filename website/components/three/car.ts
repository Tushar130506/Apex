import type * as THREE from "three";

type Three = typeof THREE;

/** A generic open-wheel single-seater built from simple shapes. No team livery. */
export function buildCar(T: Three): THREE.Group {
  const car = new T.Group();
  const body = new T.MeshStandardMaterial({ color: 0xdfe6ea, metalness: 0.35, roughness: 0.35 });
  const dark = new T.MeshStandardMaterial({ color: 0x1b252c, metalness: 0.2, roughness: 0.6 });
  const accent = new T.MeshStandardMaterial({ color: 0xf0b43c, metalness: 0.3, roughness: 0.4 });
  const tyre = new T.MeshStandardMaterial({ color: 0x111518, roughness: 0.9 });
  const add = (geo: THREE.BufferGeometry, mat: THREE.Material, p: [number, number, number], r: [number, number, number] = [0, 0, 0]) => {
    const m = new T.Mesh(geo, mat);
    m.position.set(...p);
    m.rotation.set(...r);
    car.add(m);
    return m;
  };

  const side = new T.Shape();
  side.moveTo(-2.35, 0.22); side.lineTo(-1.2, 0.3); side.lineTo(-0.35, 0.5); side.lineTo(0.15, 0.62);
  side.lineTo(0.9, 0.56); side.lineTo(1.9, 0.4); side.lineTo(2.05, 0.18); side.lineTo(-2.35, 0.14);
  const tub = new T.ExtrudeGeometry(side, { depth: 0.36, bevelEnabled: true, bevelSize: 0.06, bevelThickness: 0.06, bevelSegments: 3 });
  tub.translate(0, 0, -0.18);
  add(tub, body, [0, 0, 0]);
  add(new T.BoxGeometry(1.5, 0.26, 1.18), body, [0.45, 0.3, 0]); // sidepods
  add(new T.BoxGeometry(1.5, 0.05, 1.22), accent, [0.45, 0.44, 0]);
  add(new T.BoxGeometry(3.4, 0.04, 1.3), dark, [0.1, 0.1, 0]); // floor
  add(new T.BoxGeometry(0.42, 0.03, 1.7), dark, [-2.2, 0.12, 0], [0, 0, 0.12]); // front wing
  add(new T.BoxGeometry(0.3, 0.03, 1.6), accent, [-2.05, 0.18, 0], [0, 0, 0.25]);
  add(new T.BoxGeometry(0.5, 0.18, 0.02), dark, [-2.15, 0.17, 0.85]);
  add(new T.BoxGeometry(0.5, 0.18, 0.02), dark, [-2.15, 0.17, -0.85]);
  add(new T.BoxGeometry(0.34, 0.035, 1.0), dark, [1.95, 0.92, 0], [0, 0, -0.18]); // rear wing
  add(new T.BoxGeometry(0.22, 0.03, 1.0), accent, [1.8, 1.02, 0], [0, 0, -0.5]);
  add(new T.BoxGeometry(0.55, 0.62, 0.02), dark, [1.9, 0.72, 0.5]);
  add(new T.BoxGeometry(0.55, 0.62, 0.02), dark, [1.9, 0.72, -0.5]);
  add(new T.BoxGeometry(0.06, 0.5, 0.06), dark, [1.75, 0.62, 0]);
  add(new T.TorusGeometry(0.26, 0.025, 8, 24, Math.PI), dark, [-0.05, 0.62, 0], [Math.PI / 2, 0, Math.PI / 2]); // halo
  add(new T.SphereGeometry(0.13, 20, 16), accent, [0.12, 0.66, 0]); // helmet
  const wheel = new T.CylinderGeometry(0.33, 0.33, 0.38, 28);
  const rim = new T.CylinderGeometry(0.2, 0.2, 0.39, 20);
  ([[-1.55, 0.78], [-1.55, -0.78], [1.45, 0.8], [1.45, -0.8]] as const).forEach(([x, z], i) => {
    const w = add(wheel, tyre, [x, 0.33, z], [Math.PI / 2, 0, 0]);
    if (i > 1) w.scale.set(1.08, 1.15, 1.08);
    add(rim, dark, [x, 0.33, z + Math.sign(z) * 0.002], [Math.PI / 2, 0, 0]);
  });
  return car;
}

/** Dispose every geometry and material under `root`. */
export function disposeTree(root: THREE.Object3D): void {
  root.traverse((o) => {
    const m = o as THREE.Mesh;
    m.geometry?.dispose();
    const mat = m.material;
    if (Array.isArray(mat)) mat.forEach((x) => x.dispose());
    else mat?.dispose();
  });
}
