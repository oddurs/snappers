// 3D pass drawn on top of the filtered video: procedural fish meshes swimming
// in perspective around the head, plus bubbles and drifting plankton.
// Camera sits at the origin looking down -Z, so world space *is* view space.

export const FOV_Y = (50 * Math.PI) / 180;
/** Water surface height inside the dome, in dome-radius units above centre.
 *  The glass shader draws the surface; the scene pops bubbles at it. */
/** Resting water level, low enough to leave air under the rim — which is what
 *  gives the slosh somewhere to go before it spills. */
export const WATERLINE = 0.3;
/** Glass/water optics, shared by the bowl shader and everything drawn inside
 *  it. They must match or the fish stop agreeing with the water. */
export const BOWL_ETA = 0.7;
export const BOWL_THICK = 0.86; // × bowl radius
/** The opening in the top of the bowl, as an ellipse in bowl-radius units:
 *  centre height, half-width, and the foreshortened half-height. */
export const BOWL_OPEN_Y = 0.64;
export const BOWL_OPEN_R = 0.6;
export const BOWL_OPEN_SQ = 0.2;
/** Where the gravel settles in the bottom of the bowl. */
export const BOWL_BED = -0.58;
/** Saucer height above the face, in face radii. The abducted shader puts the
 *  beam apex here, so the cone lines up with the ship. */
export const BEAM_APEX = 2.15;
const HEAD_DEPTH = 3.0; // how far in front of the camera the head sits
const TAN_H = Math.tan(FOV_Y / 2);

// ---------- tiny matrix helpers (column-major, WebGL order) ----------

function perspective(aspect: number, near: number, far: number): Float32Array<ArrayBuffer> {
  const f = 1 / TAN_H;
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) / (near - far);
  m[11] = -1;
  m[14] = (2 * far * near) / (near - far);
  return m;
}

type Vec3 = [number, number, number];

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
function norm(a: Vec3): Vec3 {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
}

/** Model matrix from an orthonormal frame (forward/up/side), scale and position. */
function frameMatrix(f: Vec3, u: Vec3, s: Vec3, scale: number, p: Vec3): Float32Array {
  return new Float32Array([
    f[0] * scale, f[1] * scale, f[2] * scale, 0,
    u[0] * scale, u[1] * scale, u[2] * scale, 0,
    s[0] * scale, s[1] * scale, s[2] * scale, 0,
    p[0], p[1], p[2], 1,
  ]);
}

// ---------- fish mesh ----------

// Body is a lathe along +X: t = 0 at the tail, t = 1 at the nose. Vertex
// layout: position(3), normal(3), aux(2) where aux = (t, finFlag).
function buildFishMesh() {
  const SEG = 26;
  const RING = 12;
  const positions: Vec3[] = [];
  const aux: [number, number][] = [];
  const tris: [number, number, number][] = [];

  const profile = (t: number) => Math.pow(Math.sin(Math.PI * Math.pow(t, 1.25)), 0.7);

  for (let i = 0; i <= SEG; i++) {
    const t = i / SEG;
    const pr = profile(t);
    const ry = pr * 0.30;
    const rz = pr * 0.13; // laterally compressed, like a real fish
    const belly = -0.03 * Math.sin(Math.PI * t);
    for (let j = 0; j < RING; j++) {
      const a = (j / RING) * Math.PI * 2;
      positions.push([t - 0.5, Math.sin(a) * ry + belly, Math.cos(a) * rz]);
      aux.push([t, 0]);
    }
  }
  for (let i = 0; i < SEG; i++) {
    for (let j = 0; j < RING; j++) {
      const a = i * RING + j;
      const b = i * RING + ((j + 1) % RING);
      const c = (i + 1) * RING + j;
      const d = (i + 1) * RING + ((j + 1) % RING);
      tris.push([a, c, b], [b, c, d]);
    }
  }

  // flat fins in the XY plane (z = 0), drawn double-sided
  const fin = (pts: Vec3[], flag: number) => {
    const base = positions.length;
    for (const p of pts) {
      positions.push(p);
      aux.push([(p[0] + 0.5) / 1.0, flag]);
    }
    for (let i = 1; i < pts.length - 1; i++) tris.push([base, base + i, base + i + 1]);
  };
  // caudal (tail) fin — forked
  fin([[-0.44, 0.05, 0], [-0.80, 0.30, 0], [-0.62, 0.0, 0], [-0.80, -0.30, 0], [-0.44, -0.05, 0]], 1);
  // dorsal fin
  fin([[0.10, 0.20, 0], [-0.04, 0.42, 0], [-0.22, 0.15, 0]], 1);

  // accumulate smooth normals from face normals
  const normals: Vec3[] = positions.map(() => [0, 0, 0]);
  for (const [ia, ib, ic] of tris) {
    const n = cross(sub(positions[ib], positions[ia]), sub(positions[ic], positions[ia]));
    for (const i of [ia, ib, ic]) {
      normals[i][0] += n[0];
      normals[i][1] += n[1];
      normals[i][2] += n[2];
    }
  }

  const data = new Float32Array(positions.length * 8);
  positions.forEach((p, i) => {
    const n = norm(normals[i]);
    data.set([p[0], p[1], p[2], n[0], n[1], n[2], aux[i][0], aux[i][1]], i * 8);
  });
  const index = new Uint16Array(tris.flat());
  return { data, index };
}

// Saucer: a lathe around Y. Profile rows are [radius, height, emissive].
function buildSaucerMesh() {
  const PROFILE: [number, number, number][] = [
    [0.00, 0.42, 0],
    [0.15, 0.39, 0],
    [0.27, 0.30, 0],
    [0.34, 0.16, 0],
    [0.58, 0.12, 0],
    [0.90, 0.05, 0],
    [1.00, 0.00, 1],
    [0.88, -0.06, 0.4],
    [0.56, -0.11, 0],
    [0.24, -0.15, 0.9],
    [0.00, -0.17, 1],
  ];
  const RING = 28;
  const positions: Vec3[] = [];
  const aux: [number, number][] = [];
  const tris: [number, number, number][] = [];

  for (const [r, y, em] of PROFILE) {
    for (let j = 0; j < RING; j++) {
      const a = (j / RING) * Math.PI * 2;
      positions.push([Math.cos(a) * r, y, Math.sin(a) * r]);
      aux.push([em, j / RING]);
    }
  }
  for (let i = 0; i < PROFILE.length - 1; i++) {
    for (let j = 0; j < RING; j++) {
      const a = i * RING + j;
      const b = i * RING + ((j + 1) % RING);
      const c = (i + 1) * RING + j;
      const d = (i + 1) * RING + ((j + 1) % RING);
      tris.push([a, b, c], [b, d, c]);
    }
  }

  const normals: Vec3[] = positions.map(() => [0, 0, 0]);
  for (const [ia, ib, ic] of tris) {
    const n = cross(sub(positions[ib], positions[ia]), sub(positions[ic], positions[ia]));
    for (const i of [ia, ib, ic]) {
      normals[i][0] += n[0];
      normals[i][1] += n[1];
      normals[i][2] += n[2];
    }
  }

  const data = new Float32Array(positions.length * 8);
  positions.forEach((p, i) => {
    const n = norm(normals[i]);
    data.set([p[0], p[1], p[2], n[0], n[1], n[2], aux[i][0], aux[i][1]], i * 8);
  });
  return { data, index: new Uint16Array(tris.flat()) };
}

// Flat-shaded boxes, appended into one buffer. aux.x tags the part so the
// shader can treat it differently (0 = solid, 1 = spinning rotor, 2 = lamp).
function addBox(
  positions: Vec3[],
  normals: Vec3[],
  aux: [number, number][],
  tris: [number, number, number][],
  c: Vec3,
  s: Vec3,
  kind: number
) {
  const faces: { n: Vec3; u: Vec3; v: Vec3 }[] = [
    { n: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] },
    { n: [0, 0, -1], u: [-1, 0, 0], v: [0, 1, 0] },
    { n: [1, 0, 0], u: [0, 0, -1], v: [0, 1, 0] },
    { n: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0] },
    { n: [0, 1, 0], u: [1, 0, 0], v: [0, 0, -1] },
    { n: [0, -1, 0], u: [1, 0, 0], v: [0, 0, 1] },
  ];
  for (const f of faces) {
    const base = positions.length;
    for (const [su, sv] of [
      [-1, -1],
      [1, -1],
      [1, 1],
      [-1, 1],
    ]) {
      positions.push([
        c[0] + (f.n[0] + f.u[0] * su + f.v[0] * sv) * s[0] * 0.5,
        c[1] + (f.n[1] + f.u[1] * su + f.v[1] * sv) * s[1] * 0.5,
        c[2] + (f.n[2] + f.u[2] * su + f.v[2] * sv) * s[2] * 0.5,
      ]);
      normals.push(f.n);
      aux.push([kind, 0]);
    }
    tris.push([base, base + 1, base + 2], [base, base + 2, base + 3]);
  }
}

function pack(positions: Vec3[], normals: Vec3[], aux: [number, number][]) {
  const data = new Float32Array(positions.length * 8);
  positions.forEach((p, i) => {
    data.set([p[0], p[1], p[2], normals[i][0], normals[i][1], normals[i][2], aux[i][0], aux[i][1]], i * 8);
  });
  return data;
}

function buildBoxMesh() {
  const p: Vec3[] = [], n: Vec3[] = [], a: [number, number][] = [], t: [number, number, number][] = [];
  addBox(p, n, a, t, [0, 0, 0], [1, 1, 1], 0);
  return { data: pack(p, n, a), index: new Uint16Array(t.flat()) };
}

// Helicopter: fuselage, tail boom and fin, a spinning rotor, and a nav lamp.
function buildHeliMesh() {
  const p: Vec3[] = [], n: Vec3[] = [], a: [number, number][] = [], t: [number, number, number][] = [];
  addBox(p, n, a, t, [0.02, 0, 0], [0.52, 0.24, 0.22], 0); // body
  addBox(p, n, a, t, [-0.42, 0.03, 0], [0.44, 0.08, 0.08], 0); // tail boom
  addBox(p, n, a, t, [-0.62, 0.11, 0], [0.07, 0.17, 0.04], 0); // tail fin
  addBox(p, n, a, t, [0.0, -0.14, 0.1], [0.34, 0.04, 0.03], 0); // skids
  addBox(p, n, a, t, [0.0, -0.14, -0.1], [0.34, 0.04, 0.03], 0);
  addBox(p, n, a, t, [0.0, 0.15, 0], [0.05, 0.06, 0.05], 0); // rotor mast
  for (let i = 0; i < 3; i++) {
    // blades are baked at fixed angles and spun in the vertex shader
    const ang = (i / 3) * Math.PI * 2;
    const c = Math.cos(ang), s = Math.sin(ang);
    const p0: Vec3[] = [], n0: Vec3[] = [], a0: [number, number][] = [], t0: [number, number, number][] = [];
    addBox(p0, n0, a0, t0, [0.34, 0, 0], [0.72, 0.012, 0.075], 1);
    const off = p.length;
    p0.forEach((q, j) => {
      p.push([q[0] * c - q[2] * s, q[1] + 0.19, q[0] * s + q[2] * c]);
      n.push([n0[j][0] * c - n0[j][2] * s, n0[j][1], n0[j][0] * s + n0[j][2] * c]);
      a.push(a0[j]);
    });
    t0.forEach(([x, y, z]) => t.push([x + off, y + off, z + off]));
  }
  addBox(p, n, a, t, [0.24, -0.1, 0], [0.06, 0.06, 0.06], 2); // nav lamp
  return { data: pack(p, n, a), index: new Uint16Array(t.flat()) };
}

// ---------- shaders ----------

// Inverse of the bowl's refraction: nudges a clip-space position so the object
// lands where the glass would show it. Applied per vertex, so a fish crossing
// the lens stretches and swells exactly like the face behind it.
const VS_LENS = `
uniform vec2 uRes;
uniform vec2 uDomeC;
uniform float uDomeR;

vec4 throughGlass(vec4 clip) {
  if (uDomeR <= 0.0 || clip.w <= 0.0) return clip;
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  vec2 suv = (clip.xy / clip.w) * 0.5 + 0.5;
  vec2 p = (suv - uDomeC) * asp;
  float d2 = dot(p, p);
  if (d2 >= uDomeR * uDomeR) return clip;
  vec3 N = normalize(vec3(p, sqrt(max(0.0, uDomeR * uDomeR - d2))));
  vec3 T = refract(vec3(0.0, 0.0, -1.0), N, ${BOWL_ETA});
  vec2 off = T.xy * ((uDomeR * ${BOWL_THICK}) / max(0.35, -T.z)) / asp;
  // Full strength through the middle — that's the fun part, fish swelling as
  // they pass your face — but eased off near the rim, where the true mapping
  // is so steep it tears a fish into a smear.
  float k = sqrt(d2) / uDomeR;
  // and eased off again inside the opening, where there is no front glass
  float hd = length(vec2(p.x / (uDomeR * ${BOWL_OPEN_R}),
                         (p.y - uDomeR * ${BOWL_OPEN_Y}) / (uDomeR * ${BOWL_OPEN_SQ})));
  float hole = smoothstep(1.03, 0.94, hd);
  suv -= off * 0.8 * (1.0 - smoothstep(0.55, 0.98, k)) * (1.0 - hole * 0.85);
  clip.xy = (suv - 0.5) * 2.0 * clip.w;
  return clip;
}
`;

const FISH_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aAux;
// per-instance, used by the school; constant (0,0,0)/(0,1) for solo fish
layout(location=3) in vec3 aOffset;
layout(location=4) in vec2 aInst; // phase jitter, size multiplier

uniform mat4 uProj;
uniform mat4 uModel;
uniform float uPhase;
uniform float uAmp;
${VS_LENS}

out vec3 vNormal;
out vec3 vViewPos;
out vec3 vLocal;
out float vT;
out float vLocalY;
out float vFin;

void main() {
  vec3 p = aPos;
  // travelling wave down the body: nothing at the nose, most at the tail
  float falloff = pow(clamp(0.62 - aPos.x, 0.0, 1.2), 1.7);
  p.z += sin(uPhase + aInst.x - aPos.x * 6.0) * uAmp * falloff;
  p = p * aInst.y + aOffset;
  vec4 wp = uModel * vec4(p, 1.0);
  vViewPos = wp.xyz;
  vNormal = mat3(uModel) * aNormal;
  vLocal = aPos; // undeformed, so scales and eyes don't swim across the body
  vT = aAux.x;
  vFin = aAux.y;
  vLocalY = aPos.y;
  gl_Position = throughGlass(uProj * wp);
}`;

// Shared by fish and point sprites: hides anything that is both behind the
// head plane and inside the person silhouette.
const OCCLUSION = `
uniform sampler2D uMask;
uniform float uHasMask;
uniform vec2 uTexScale;
uniform float uMirror;
uniform float uHeadZ;
uniform vec2 uDomeC;
uniform float uDomeR;

// Where the glass pulls its content from. Inside the bowl your head is drawn
// magnified, so the mask has to be read through the same lens or the fish would
// disappear behind a silhouette that isn't where you can see it.
vec2 glassSample(vec2 suv) {
  if (uDomeR <= 0.0) return suv;
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  vec2 p = (suv - uDomeC) * asp;
  float d2 = dot(p, p);
  if (d2 >= uDomeR * uDomeR) return suv;
  vec3 N = normalize(vec3(p, sqrt(max(0.0, uDomeR * uDomeR - d2))));
  vec3 T = refract(vec3(0.0, 0.0, -1.0), N, ${BOWL_ETA});
  return suv + T.xy * ((uDomeR * ${BOWL_THICK}) / max(0.35, -T.z)) / asp;
}

float personAt(vec2 suv) {
  if (uHasMask < 0.5) return 0.0;
  vec2 t = glassSample(suv);
  if (uMirror > 0.5) t.x = 1.0 - t.x;
  t = (t - 0.5) * uTexScale + 0.5;
  if (t.x < 0.0 || t.x > 1.0 || t.y < 0.0 || t.y > 1.0) return 0.0;
  return texture(uMask, t).a;
}

// dithered cutout so the silhouette edge doesn't read as a hard staircase
bool occluded(vec2 suv, float viewZ) {
  if (viewZ > uHeadZ) return false;
  float m = personAt(suv);
  float d = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453);
  return m > 0.5 + (d - 0.5) * 0.35;
}
`;

const FISH_FS = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vViewPos;
in vec3 vLocal;
in float vT;
in float vLocalY;
in float vFin;
out vec4 outColor;

uniform vec2 uRes;
uniform vec3 uColorA;
uniform vec3 uColorB;
uniform vec3 uWater;
uniform float uHeadR;
uniform float uAlpha;
${OCCLUSION}

void main() {
  vec2 suv = gl_FragCoord.xy / uRes;
  if (occluded(suv, vViewPos.z)) discard;

  vec3 N = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
  vec3 V = normalize(-vViewPos);
  vec3 L = normalize(vec3(-0.45, 0.75, 0.5));
  vec3 H = normalize(L + V);
  float diff = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, H), 0.0), 42.0);
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  // pale belly, saturated back, faint vertical banding
  vec3 base = mix(uColorB, uColorA, smoothstep(-0.16, 0.22, vLocalY));
  base *= 0.88 + 0.12 * sin(vT * 30.0);
  base = mix(base, uColorA * 1.25 + 0.1, vFin * 0.45);

  // overlapping scales, laid out along the body and around the girth
  float ang = atan(vLocal.z, vLocal.y) / 3.14159;
  vec2 sp = vec2(vT * 30.0, ang * 9.0);
  sp.x += mod(floor(sp.y), 2.0) * 0.5; // brick offset
  float sd = length((fract(sp) - 0.5) * vec2(1.0, 1.25));
  float scale = smoothstep(0.5, 0.16, sd) * (1.0 - vFin) * smoothstep(0.06, 0.2, vT);
  base *= 0.9 + 0.2 * scale;
  spec *= 0.6 + 0.9 * scale;

  vec3 col = base * (0.5 + 0.75 * diff) + spec * 1.6 + fres * uWater * 0.5;

  // fins are thin: light coming from behind glows through them
  float back = pow(max(dot(-N, L), 0.0), 2.0);
  col += vFin * back * (uColorA * 0.7 + 0.25);

  // thin-film sheen at grazing angles — wet, oil-slick shimmer
  vec3 sheen = 0.5 + 0.5 * cos(6.2831 * (vec3(0.0, 0.33, 0.67) + fres * 1.7 + vT * 0.6));
  col += sheen * fres * 0.4;

  // eye: golden iris, dark pupil, and a hot catchlight that blooms
  float ed = length(vec2(vLocal.x - 0.30, vLocal.y - 0.075) * vec2(1.0, 1.1));
  float lid = (1.0 - vFin) * smoothstep(0.10, 0.085, ed);
  col = mix(col, vec3(0.95, 0.72, 0.12), lid);
  col = mix(col, vec3(0.02), lid * smoothstep(0.048, 0.034, ed));
  col += lid * smoothstep(0.024, 0.0, length(vec2(vLocal.x - 0.318, vLocal.y - 0.096))) * 2.4;

  // water absorption: fish deeper into the tank wash out toward the tint
  float depth = clamp((uHeadZ - vViewPos.z) / max(uHeadR * 2.0, 1e-4), -1.0, 1.0);
  col = mix(col, uWater, clamp(0.08 + depth * 0.3, 0.0, 0.42));

  // glass sheen near the rim, and a soft fade so nothing clips on the edge
  vec2 dp = (suv - uDomeC) * vec2(uRes.x / uRes.y, 1.0);
  float k = length(dp) / max(uDomeR, 1e-4);
  col += smoothstep(0.82, 1.0, k) * vec3(0.3, 0.55, 0.65) * 0.45;

  outColor = vec4(col, uAlpha * smoothstep(1.03, 0.95, k));
}`;

const BUILDING_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aAux;
layout(location=3) in vec3 aOffset;
layout(location=4) in vec3 aScale;
layout(location=5) in float aSeed;

uniform mat4 uProj;

out vec3 vNormal;
out vec3 vViewPos;
out vec3 vLocal;
out vec3 vScale;
out float vSeed;

void main() {
  vec3 wp = aPos * aScale + aOffset;
  vViewPos = wp;
  vNormal = aNormal;
  vLocal = aPos;
  vScale = aScale;
  vSeed = aSeed;
  gl_Position = uProj * vec4(wp, 1.0);
}`;

const BUILDING_FS = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vViewPos;
in vec3 vLocal;
in vec3 vScale;
in float vSeed;
out vec4 outColor;

uniform vec2 uRes;
uniform float uTime;
uniform float uAlpha;
${OCCLUSION}

float h21(vec2 p) {
  return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
  vec2 suv = gl_FragCoord.xy / uRes;
  if (occluded(suv, vViewPos.z)) discard;

  vec3 N = normalize(vNormal);
  // concrete, lit only by the city's own glow — these are silhouettes
  float up = max(0.0, N.y);
  vec3 col = mix(vec3(0.045, 0.05, 0.075), vec3(0.10, 0.10, 0.13), up);
  col += vec3(0.25, 0.12, 0.05) * max(0.0, -N.y) * 0.6; // sodium bounce underneath

  // windows on the vertical faces, sized in world units so every tower matches
  if (up < 0.5) {
    vec2 face = abs(N.x) > 0.5 ? vec2(vLocal.z * vScale.z, vLocal.y * vScale.y)
                               : vec2(vLocal.x * vScale.x, vLocal.y * vScale.y);
    vec2 g = face * vec2(7.0, 9.0);
    vec2 cell = floor(g);
    vec2 f = fract(g);
    float pane = step(0.18, f.x) * step(f.x, 0.82) * step(0.22, f.y) * step(f.y, 0.78);
    float r = h21(cell + vSeed * 13.7);
    float lit = step(0.52, r);
    // a few windows flicker; the rest hold steady
    float flick = r > 0.93 ? step(0.5, fract(uTime * (0.7 + r) + r * 10.0)) : 1.0;
    vec3 warm = mix(vec3(1.0, 0.72, 0.32), vec3(0.75, 0.85, 1.0), step(0.86, r));
    col += pane * lit * flick * warm * 1.7;
  }

  outColor = vec4(col, uAlpha);
}`;

const HELI_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aAux; // kind: 0 solid, 1 rotor, 2 lamp

uniform mat4 uProj;
uniform mat4 uModel;
uniform float uSpin;

out vec3 vNormal;
out vec3 vViewPos;
out float vKind;

void main() {
  vec3 p = aPos;
  vec3 n = aNormal;
  if (aAux.x > 0.5 && aAux.x < 1.5) {
    float c = cos(uSpin), s = sin(uSpin);
    p = vec3(p.x * c - p.z * s, p.y, p.x * s + p.z * c);
    n = vec3(n.x * c - n.z * s, n.y, n.x * s + n.z * c);
  }
  vec4 wp = uModel * vec4(p, 1.0);
  vViewPos = wp.xyz;
  vNormal = mat3(uModel) * n;
  vKind = aAux.x;
  gl_Position = uProj * wp;
}`;

const HELI_FS = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vViewPos;
in float vKind;
out vec4 outColor;

uniform vec2 uRes;
uniform float uTime;
uniform float uAlpha;
uniform float uBlink;
${OCCLUSION}

void main() {
  vec2 suv = gl_FragCoord.xy / uRes;
  if (occluded(suv, vViewPos.z)) discard;

  vec3 N = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
  vec3 V = normalize(-vViewPos);
  vec3 L = normalize(vec3(-0.3, 0.7, 0.6));
  float diff = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, normalize(L + V)), 0.0), 50.0);

  if (vKind > 1.5) {
    // navigation lamp, bright enough to bloom
    outColor = vec4(vec3(3.0, 0.25, 0.2) * uBlink + vec3(0.2, 0.02, 0.02), uAlpha);
    return;
  }

  vec3 col = vec3(0.09, 0.10, 0.12) * (0.35 + 0.8 * diff) + spec * 0.9;
  col += vec3(0.5, 0.28, 0.1) * max(0.0, -N.y) * 0.5; // lit from the city below

  // spinning rotor reads as a translucent disc rather than strobing blades
  float a = vKind > 0.5 ? 0.30 : uAlpha;
  outColor = vec4(col + (vKind > 0.5 ? 0.06 : 0.0), a * uAlpha);
}`;

const SAUCER_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNormal;
layout(location=2) in vec2 aAux; // emissive, angle around the hull

uniform mat4 uProj;
uniform mat4 uModel;

out vec3 vNormal;
out vec3 vViewPos;
out vec2 vAux;

void main() {
  vec4 wp = uModel * vec4(aPos, 1.0);
  vViewPos = wp.xyz;
  vNormal = mat3(uModel) * aNormal;
  vAux = aAux;
  gl_Position = uProj * wp;
}`;

const SAUCER_FS = `#version 300 es
precision highp float;
in vec3 vNormal;
in vec3 vViewPos;
in vec2 vAux;
out vec4 outColor;

uniform vec2 uRes;
uniform float uTime;
uniform float uAlpha;

void main() {
  vec3 N = normalize(vNormal) * (gl_FrontFacing ? 1.0 : -1.0);
  vec3 V = normalize(-vViewPos);
  vec3 L = normalize(vec3(-0.3, 0.85, 0.5));
  float diff = max(dot(N, L), 0.0);
  float spec = pow(max(dot(N, normalize(L + V)), 0.0), 70.0);
  float fres = pow(1.0 - max(dot(N, V), 0.0), 3.0);

  // brushed hull
  vec3 col = vec3(0.20, 0.23, 0.28) * (0.28 + 0.75 * diff);
  col += spec * 1.8;
  col += fres * vec3(0.35, 0.6, 0.85) * 0.5;

  // running lights chasing around the rim, plus the beam emitter underneath
  float chase = pow(max(0.0, sin(vAux.y * 6.2831 * 8.0 - uTime * 3.2)), 8.0);
  vec3 glow = mix(vec3(0.3, 1.0, 0.5), vec3(0.6, 0.9, 1.0), 0.5 + 0.5 * sin(uTime * 1.7));
  col += vAux.x * (0.25 + 2.6 * chase) * glow;

  outColor = vec4(col, uAlpha);
}`;

const POINT_VS = `#version 300 es
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aAttr; // size, alpha, unused

uniform mat4 uProj;
uniform float uPixPerWorld;
${VS_LENS}

out float vAlpha;
out float vViewZ;
out float vSizePx;

void main() {
  vAlpha = aAttr.y;
  vViewZ = aPos.z;
  gl_Position = throughGlass(uProj * vec4(aPos, 1.0));
  vSizePx = clamp(aAttr.x * uPixPerWorld / max(-aPos.z, 0.1), 1.0, 64.0);
  gl_PointSize = vSizePx;
}`;

const MOTE_FS = `#version 300 es
precision highp float;
in float vAlpha;
in float vViewZ;
in float vSizePx;
out vec4 outColor;

uniform vec2 uRes;
uniform vec3 uColor;
uniform float uGain;
${OCCLUSION}

void main() {
  vec2 suv = gl_FragCoord.xy / uRes;
  if (occluded(suv, vViewZ)) discard;
  float d = length(gl_PointCoord * 2.0 - 1.0);
  if (d > 1.0) discard;
  outColor = vec4(uColor, vAlpha * smoothstep(1.0, 0.0, d) * uGain);
}`;

// Bubbles are little lenses: each one bends the already-rendered scene behind
// it, which is why this pass runs after the scene has been resolved to uScene.
const BUBBLE_FS = `#version 300 es
precision highp float;
in float vAlpha;
in float vViewZ;
in float vSizePx;
out vec4 outColor;

uniform vec2 uRes;
uniform sampler2D uScene;
${OCCLUSION}

void main() {
  vec2 suv = gl_FragCoord.xy / uRes;
  if (occluded(suv, vViewZ)) discard;

  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float d = length(c);
  if (d > 1.0) discard;

  // treat the sprite as a sphere and refract through its surface
  vec3 nrm = vec3(c, sqrt(max(0.0, 1.0 - d * d)));
  vec2 off = -nrm.xy * (1.0 - nrm.z) * 1.15 * (vSizePx / uRes);
  vec3 bg = vec3(
    texture(uScene, suv + off * 1.05).r,
    texture(uScene, suv + off).g,
    texture(uScene, suv + off * 0.95).b
  );

  float rim = smoothstep(0.55, 0.99, d);
  float pip = smoothstep(0.42, 0.0, length(c - vec2(-0.34, 0.34)));
  vec3 col = bg * (0.9 + 0.35 * rim) + vec3(0.45, 0.78, 0.9) * rim * 0.4 + vec3(2.4) * pip * 0.7;
  float a = vAlpha * clamp(0.30 + rim * 0.85 + pip, 0.0, 1.0);
  outColor = vec4(col, a);
}`;

// ---------- swimmers ----------

interface FishDef {
  colorA: Vec3;
  colorB: Vec3;
  size: number; // body length, in head-radius units
  orbit: number;
  speed: number;
  phase: number;
  tilt: number;
  az: number;
  bubbly: number;
}

// Sizes allow for the glass: anything crossing the middle of the bowl is
// magnified by the water, so they are modelled smaller than they read.
const FISH: FishDef[] = [
  { colorA: [1.0, 0.45, 0.06], colorB: [1.0, 0.88, 0.6], size: 0.38, orbit: 0.58, speed: 1.05, phase: 0.9, tilt: 0.22, az: 0.1, bubbly: 1.8 },
  { colorA: [0.22, 0.58, 1.0], colorB: [0.85, 0.95, 1.0], size: 0.27, orbit: 0.66, speed: -0.78, phase: 3.7, tilt: -0.35, az: 0.9, bubbly: 0.6 },
  { colorA: [1.0, 0.8, 0.12], colorB: [1.0, 0.98, 0.82], size: 0.21, orbit: 0.50, speed: 1.45, phase: 5.3, tilt: 0.55, az: -0.6, bubbly: 0.4 },
];

interface Bubble {
  p: Vec3;
  r: number;
  vy: number;
  drift: number;
  age: number;
  life: number;
}

interface Mote {
  a: number; // spherical placement
  b: number;
  rad: number;
  spin: number;
}

interface Debris {
  ang: number;
  rad: number;
  y: number; // 0 at the head, 1 at the saucer
  spin: number;
  rise: number;
}

// Skyline layout: normalised so it re-derives from the viewport every frame and
// survives rotation. depth < HEAD_DEPTH puts a tower in front of you.
interface Tower {
  x: number; // NDC across the frame
  depth: number;
  w: number; // NDC width
  top: number; // NDC height of the roofline
  seed: number;
}

const TOWERS: Tower[] = (() => {
  const out: Tower[] = [];
  let s = 1;
  const rnd = () => (s = (s * 16807) % 2147483647) / 2147483647;
  // Widths are in screen units, so the near row has to be explicitly wider and
  // taller than the far one — perspective alone can't do it when every row is
  // laid out in NDC. depth 2.1 is nearer than the head, so that row occludes you.
  for (const [depth, count, wLo, wHi, lo, hi] of [
    [5.0, 11, 0.07, 0.12, -0.80, -0.46],
    [3.6, 8, 0.11, 0.18, -0.84, -0.30],
    [2.1, 5, 0.18, 0.30, -0.9, -0.12],
  ] as const) {
    for (let i = 0; i < count; i++) {
      out.push({
        x: -1.15 + (2.3 * (i + 0.5)) / count + (rnd() - 0.5) * 0.14,
        depth,
        w: wLo + rnd() * (wHi - wLo),
        top: lo + rnd() * (hi - lo),
        seed: rnd() * 100,
      });
    }
  }
  return out;
})();

interface Drop {
  p: Vec3;
  v: Vec3;
  r: number;
  age: number;
}

export interface SceneParams {
  mode: "fish" | "saucer" | "city";
  /** Water surface tilt, and how hard it is currently sloshing. */
  sloshX?: number;
  spill?: number;
  headX: number; // canvas uv, y-up
  headY: number;
  headR: number; // scene unit radius, canvas uv-y units
  alpha: number;
  mouthX: number;
  mouthY: number;
  mouthOpen: number;
  dt: number;
  time: number;
  maskTex: WebGLTexture | null;
  texScale: [number, number];
  mirror: boolean;
}

const SCHOOL_N = 9;

export class Scene3D {
  private gl: WebGL2RenderingContext;
  private fishProg: WebGLProgram;
  private moteProg: WebGLProgram;
  private bubbleProg: WebGLProgram;
  private saucerProg: WebGLProgram;
  private saucerVao: WebGLVertexArrayObject;
  private saucerCount: number;
  private saucerU: Record<string, WebGLUniformLocation | null> = {};
  private debris: Debris[] = [];
  private buildingProg: WebGLProgram;
  private buildingVao: WebGLVertexArrayObject;
  private buildingBuf: WebGLBuffer;
  private buildingCount: number;
  private buildingU: Record<string, WebGLUniformLocation | null> = {};
  private heliProg: WebGLProgram;
  private heliVao: WebGLVertexArrayObject;
  private heliCount: number;
  private heliU: Record<string, WebGLUniformLocation | null> = {};
  private towerData = new Float32Array(TOWERS.length * 7);
  private fishVao: WebGLVertexArrayObject;
  private schoolVao: WebGLVertexArrayObject;
  private fishCount: number;
  private pointVao: WebGLVertexArrayObject;
  private pointBuf: WebGLBuffer;
  private fishU: Record<string, WebGLUniformLocation | null> = {};
  private moteU: Record<string, WebGLUniformLocation | null> = {};
  private bubbleU: Record<string, WebGLUniformLocation | null> = {};
  private t = 0;
  private boost = 1;
  private bubbles: Bubble[] = [];
  private drops: Drop[] = [];
  private motes: Mote[] = [];
  private pointData = new Float32Array(0);
  // carried from the opaque pass to the later bubble pass
  private pending = {
    proj: new Float32Array(16) as Float32Array<ArrayBuffer>,
    hasMask: 0,
    headZ: 0,
    alpha: 0,
    pixPerWorld: 1,
    domeC: [0, 0] as [number, number],
    domeR: 0,
  };
  private pendingTexScale: [number, number] = [1, 1];
  private pendingMirror = false;

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.fishProg = this.link(FISH_VS, FISH_FS);
    this.moteProg = this.link(POINT_VS, MOTE_FS);
    this.bubbleProg = this.link(POINT_VS, BUBBLE_FS);

    for (const n of ["uProj", "uModel", "uPhase", "uAmp", "uRes", "uColorA", "uColorB", "uWater", "uDomeC", "uDomeR", "uHeadR", "uHeadZ", "uAlpha", "uMask", "uHasMask", "uTexScale", "uMirror"]) {
      this.fishU[n] = gl.getUniformLocation(this.fishProg, n);
    }
    this.saucerProg = this.link(SAUCER_VS, SAUCER_FS);
    for (const n of ["uProj", "uModel", "uRes", "uTime", "uAlpha"]) {
      this.saucerU[n] = gl.getUniformLocation(this.saucerProg, n);
    }

    const pointNames = ["uProj", "uPixPerWorld", "uRes", "uMask", "uHasMask", "uTexScale", "uMirror", "uHeadZ", "uDomeC", "uDomeR"];
    for (const n of [...pointNames, "uColor", "uGain"]) {
      this.moteU[n] = gl.getUniformLocation(this.moteProg, n);
    }
    for (const n of [...pointNames, "uScene"]) {
      this.bubbleU[n] = gl.getUniformLocation(this.bubbleProg, n);
    }

    const mesh = buildFishMesh();
    this.fishCount = mesh.index.length;
    const vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, mesh.data, gl.STATIC_DRAW);
    const ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, mesh.index, gl.STATIC_DRAW);

    const bindMesh = () => {
      const stride = 8 * 4;
      gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
      gl.enableVertexAttribArray(0);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(1);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, stride, 12);
      gl.enableVertexAttribArray(2);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, stride, 24);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    };

    // solo fish: instance attributes stay disabled and fall back to the
    // generic values set at draw time
    this.fishVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.fishVao);
    bindMesh();

    // school: one instanced draw for a loose flock of small fish
    this.schoolVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.schoolVao);
    bindMesh();
    const inst = new Float32Array(SCHOOL_N * 5);
    for (let i = 0; i < SCHOOL_N; i++) {
      const row = i % 3;
      const col = Math.floor(i / 3);
      inst.set(
        [
          (col - 1) * 2.3 + (row - 1) * 0.7,
          (row - 1) * 1.15 + Math.sin(i * 2.7) * 0.3,
          Math.cos(i * 1.9) * 1.6,
          i * 1.7, // phase jitter so they don't beat in unison
          0.8 + ((i * 37) % 10) / 25,
        ],
        i * 5
      );
    }
    const instBuf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, instBuf);
    gl.bufferData(gl.ARRAY_BUFFER, inst, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(3);
    gl.vertexAttribPointer(3, 3, gl.FLOAT, false, 5 * 4, 0);
    gl.vertexAttribDivisor(3, 1);
    gl.enableVertexAttribArray(4);
    gl.vertexAttribPointer(4, 2, gl.FLOAT, false, 5 * 4, 12);
    gl.vertexAttribDivisor(4, 1);

    // --- city: instanced towers ---
    this.buildingProg = this.link(BUILDING_VS, BUILDING_FS);
    for (const n of ["uProj", "uRes", "uTime", "uAlpha", "uMask", "uHasMask", "uTexScale", "uMirror", "uHeadZ", "uDomeC", "uDomeR"]) {
      this.buildingU[n] = gl.getUniformLocation(this.buildingProg, n);
    }
    const box = buildBoxMesh();
    this.buildingCount = box.index.length;
    this.buildingVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.buildingVao);
    const bvbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bvbo);
    gl.bufferData(gl.ARRAY_BUFFER, box.data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
    const bibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, box.index, gl.STATIC_DRAW);
    this.buildingBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buildingBuf);
    for (const [loc, size, off] of [[3, 3, 0], [4, 3, 12], [5, 1, 24]] as const) {
      gl.enableVertexAttribArray(loc);
      gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 28, off);
      gl.vertexAttribDivisor(loc, 1);
    }

    // --- city: helicopters ---
    this.heliProg = this.link(HELI_VS, HELI_FS);
    for (const n of ["uProj", "uModel", "uSpin", "uRes", "uTime", "uAlpha", "uBlink", "uMask", "uHasMask", "uTexScale", "uMirror", "uHeadZ", "uDomeC", "uDomeR"]) {
      this.heliU[n] = gl.getUniformLocation(this.heliProg, n);
    }
    const heli = buildHeliMesh();
    this.heliCount = heli.index.length;
    this.heliVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.heliVao);
    const hvbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, hvbo);
    gl.bufferData(gl.ARRAY_BUFFER, heli.data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
    const hibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, hibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, heli.index, gl.STATIC_DRAW);

    const saucer = buildSaucerMesh();
    this.saucerCount = saucer.index.length;
    this.saucerVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.saucerVao);
    const svbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, svbo);
    gl.bufferData(gl.ARRAY_BUFFER, saucer.data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
    gl.enableVertexAttribArray(2);
    gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
    const sibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, sibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, saucer.index, gl.STATIC_DRAW);

    for (let i = 0; i < 70; i++) {
      this.debris.push({
        ang: Math.random() * Math.PI * 2,
        rad: 0.2 + Math.random() * 1.1,
        y: Math.random(),
        spin: 0.6 + Math.random() * 1.4,
        rise: 0.12 + Math.random() * 0.22,
      });
    }

    this.pointVao = gl.createVertexArray()!;
    gl.bindVertexArray(this.pointVao);
    this.pointBuf = gl.createBuffer()!;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 6 * 4, 0);
    gl.enableVertexAttribArray(1);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 6 * 4, 12);
    gl.bindVertexArray(null);

    for (let i = 0; i < 90; i++) {
      this.motes.push({
        a: Math.random() * Math.PI * 2,
        b: Math.random() * Math.PI - Math.PI / 2,
        rad: 0.35 + Math.random() * 0.62,
        spin: 0.05 + Math.random() * 0.18,
      });
    }
  }

  private compile(type: number, src: string): WebGLShader {
    const gl = this.gl;
    const sh = gl.createShader(type)!;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(`3D shader compile error: ${gl.getShaderInfoLog(sh)}`);
    }
    return sh;
  }

  private link(vs: string, fs: string): WebGLProgram {
    const gl = this.gl;
    const p = gl.createProgram()!;
    gl.attachShader(p, this.compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, this.compile(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(`3D program link error: ${gl.getProgramInfoLog(p)}`);
    }
    return p;
  }

  /** canvas uv (y-up) -> world/view position at the given depth. */
  private uvToWorld(u: number, v: number, aspect: number, depth: number): Vec3 {
    return [
      (u * 2 - 1) * aspect * depth * TAN_H,
      (v * 2 - 1) * depth * TAN_H,
      -depth,
    ];
  }

  draw(p: SceneParams) {
    const gl = this.gl;
    const W = gl.drawingBufferWidth;
    const H = gl.drawingBufferHeight;
    const aspect = W / H;
    const proj = perspective(aspect, 0.1, 100);

    const center = this.uvToWorld(p.headX, p.headY, aspect, HEAD_DEPTH);
    // dome radius in world units (matches the shader's uFaceR * 2.1)
    const R = p.headR * 2 * HEAD_DEPTH * TAN_H;
    const water: Vec3 = [0.24, 0.55, 0.62];

    // mouth-open makes the school dart
    this.boost += (1 + p.mouthOpen * 2.4 - this.boost) * Math.min(1, p.dt * 6);
    this.t += p.dt * this.boost;

    // ----- mask texture (uploaded by GLRenderer, shared on unit 1) -----
    let hasMask = 0;
    if (p.maskTex) {
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, p.maskTex);
      gl.activeTexture(gl.TEXTURE0);
      hasMask = 1;
    }

    if (p.mode === "saucer") {
      this.drawSaucer(p, proj, center, R, hasMask, W, H);
      return;
    }
    if (p.mode === "city") {
      this.drawCity(p, proj, center, R, hasMask, W, H, aspect);
      return;
    }

    // ----- fish placement -----
    const swimmers = FISH.map((f) => {
      const th = f.phase + this.t * f.speed;
      const ct = Math.cos(f.tilt);
      const st = Math.sin(f.tilt);
      const ca = Math.cos(f.az);
      const sa = Math.sin(f.az);
      // orbit basis: a unit circle rotated by tilt (about X) then az (about Y)
      const e1: Vec3 = [ca, 0, -sa];
      const e2: Vec3 = [sa * ct, st, ca * ct];
      const rad = R * f.orbit * (1 + 0.05 * Math.sin(this.t * 0.9 + f.phase));
      const pos: Vec3 = [
        center[0] + rad * (Math.cos(th) * e1[0] + Math.sin(th) * e2[0]),
        center[1] + rad * (Math.cos(th) * e1[1] + Math.sin(th) * e2[1]),
        center[2] + rad * (Math.cos(th) * e1[2] + Math.sin(th) * e2[2]),
      ];
      const dir = Math.sign(f.speed);
      const fwd = norm([
        dir * (-Math.sin(th) * e1[0] + Math.cos(th) * e2[0]),
        dir * (-Math.sin(th) * e1[1] + Math.cos(th) * e2[1]),
        dir * (-Math.sin(th) * e1[2] + Math.cos(th) * e2[2]),
      ]);
      const side = norm(cross(fwd, [0, 1, 0]));
      const up = norm(cross(side, fwd));
      // bank into the turn
      const bank = 0.35 * dir;
      const cb = Math.cos(bank);
      const sb = Math.sin(bank);
      const upB: Vec3 = [
        up[0] * cb + side[0] * sb,
        up[1] * cb + side[1] * sb,
        up[2] * cb + side[2] * sb,
      ];
      const sideB: Vec3 = [
        side[0] * cb - up[0] * sb,
        side[1] * cb - up[1] * sb,
        side[2] * cb - up[2] * sb,
      ];
      return { f, pos, fwd, up: upB, side: sideB, size: R * f.size };
    });

    // ----- spawn bubbles -----
    for (const s of swimmers) {
      if (s.f.bubbly > 0 && Math.random() < p.dt * s.f.bubbly * this.boost) {
        this.bubbles.push({
          p: [
            s.pos[0] + s.fwd[0] * s.size * 0.45,
            s.pos[1] + s.fwd[1] * s.size * 0.45,
            s.pos[2] + s.fwd[2] * s.size * 0.45,
          ],
          r: R * (0.018 + Math.random() * 0.022),
          vy: R * (0.32 + Math.random() * 0.4),
          drift: (Math.random() - 0.5) * R * 0.3,
          age: 0,
          life: 2.4,
        });
      }
    }
    if (p.mouthOpen > 0.25 && Math.random() < p.dt * p.mouthOpen * 22) {
      const m = this.uvToWorld(p.mouthX, p.mouthY, aspect, HEAD_DEPTH - R * 0.35);
      this.bubbles.push({
        p: [m[0] + (Math.random() - 0.5) * R * 0.12, m[1], m[2]],
        r: R * (0.022 + Math.random() * 0.03),
        vy: R * (0.5 + Math.random() * 0.5),
        drift: (Math.random() - 0.5) * R * 0.4,
        age: 0,
        life: 2.0,
      });
    }

    // Slosh hard enough and water goes over the rim: droplets launch from the
    // lip on the side the surface is piling up against, then fall away.
    const spill = p.spill ?? 0;
    const side = Math.sign(p.sloshX ?? 0) || 1;
    if (spill > 0 && Math.random() < p.dt * spill * 150) {
      const spread = (Math.random() - 0.5) * 0.5;
      this.drops.push({
        p: [
          center[0] + side * BOWL_OPEN_R * R * (0.75 + Math.random() * 0.4),
          center[1] + BOWL_OPEN_Y * R + (Math.random() - 0.4) * R * 0.1,
          center[2] + spread * R * 0.5,
        ],
        v: [
          side * R * (0.7 + Math.random() * 1.4) * (0.5 + spill),
          R * (0.7 + Math.random() * 1.2),
          spread * R * 0.4,
        ],
        r: R * (0.03 + Math.random() * 0.055),
        age: 0,
      });
    }
    this.drops = this.drops.filter((b) => {
      b.age += p.dt;
      b.v[1] -= R * 4.2 * p.dt; // gravity, in bowl radii
      b.p[0] += b.v[0] * p.dt;
      b.p[1] += b.v[1] * p.dt;
      b.p[2] += b.v[2] * p.dt;
      return b.age < 1.5 && b.p[1] > center[1] - R * 3.0;
    });
    if (this.drops.length > 160) this.drops.splice(0, this.drops.length - 160);

    // bubbles pop when they reach the water surface, not the top of the glass
    const surfaceY = center[1] + R * WATERLINE;
    this.bubbles = this.bubbles.filter((b) => {
      b.age += p.dt;
      b.p[1] += b.vy * p.dt;
      b.p[0] += Math.sin(b.age * 5) * b.drift * p.dt;
      return b.age < b.life && b.p[1] < surfaceY;
    });
    if (this.bubbles.length > 220) this.bubbles.splice(0, this.bubbles.length - 220);

    // ----- draw fish (back to front so the confidence fade blends cleanly) -----
    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.CULL_FACE);

    gl.useProgram(this.fishProg);
    gl.bindVertexArray(this.fishVao);
    gl.uniformMatrix4fv(this.fishU.uProj, false, proj);
    gl.uniform2f(this.fishU.uRes, W, H);
    gl.uniform3fv(this.fishU.uWater, water);
    gl.uniform2f(this.fishU.uDomeC, p.headX, p.headY);
    gl.uniform1f(this.fishU.uDomeR, p.headR);
    gl.uniform1f(this.fishU.uHeadR, R);
    gl.uniform1f(this.fishU.uHeadZ, center[2]);
    gl.uniform1f(this.fishU.uAlpha, p.alpha);
    gl.uniform1i(this.fishU.uMask, 1);
    gl.uniform1f(this.fishU.uHasMask, hasMask);
    gl.uniform2f(this.fishU.uTexScale, p.texScale[0], p.texScale[1]);
    gl.uniform1f(this.fishU.uMirror, p.mirror ? 1 : 0);

    gl.vertexAttrib3f(3, 0, 0, 0); // solo fish: no instance offset, unit size
    gl.vertexAttrib2f(4, 0, 1);
    swimmers.sort((a, b) => a.pos[2] - b.pos[2]);
    for (const s of swimmers) {
      gl.uniformMatrix4fv(
        this.fishU.uModel,
        false,
        frameMatrix(s.fwd, s.up, s.side, s.size, s.pos)
      );
      gl.uniform1f(this.fishU.uPhase, this.t * (6 + 4 * this.boost) * Math.sign(s.f.speed));
      gl.uniform1f(this.fishU.uAmp, 0.1 + 0.05 * this.boost);
      gl.uniform3fv(this.fishU.uColorA, s.f.colorA);
      gl.uniform3fv(this.fishU.uColorB, s.f.colorB);
      gl.drawElements(gl.TRIANGLES, this.fishCount, gl.UNSIGNED_SHORT, 0);
    }

    // ----- the school: one instanced draw, all swimming in formation -----
    {
      const th = this.t * 0.62 + 2.2;
      const e1: Vec3 = [Math.cos(-0.5), 0, -Math.sin(-0.5)];
      const e2: Vec3 = [Math.sin(-0.5) * 0.9, -0.42, Math.cos(-0.5) * 0.9];
      const rad = R * 0.86;
      const pos: Vec3 = [
        center[0] + rad * (Math.cos(th) * e1[0] + Math.sin(th) * e2[0]),
        center[1] + rad * (Math.cos(th) * e1[1] + Math.sin(th) * e2[1]) - R * 0.18,
        center[2] + rad * (Math.cos(th) * e1[2] + Math.sin(th) * e2[2]),
      ];
      const fwd = norm([
        -Math.sin(th) * e1[0] + Math.cos(th) * e2[0],
        -Math.sin(th) * e1[1] + Math.cos(th) * e2[1],
        -Math.sin(th) * e1[2] + Math.cos(th) * e2[2],
      ]);
      const side = norm(cross(fwd, [0, 1, 0]));
      const up = norm(cross(side, fwd));
      const size = R * 0.1;
      gl.bindVertexArray(this.schoolVao);
      gl.uniformMatrix4fv(this.fishU.uModel, false, frameMatrix(fwd, up, side, size, pos));
      gl.uniform1f(this.fishU.uPhase, this.t * (9 + 5 * this.boost));
      gl.uniform1f(this.fishU.uAmp, 0.14 + 0.06 * this.boost);
      gl.uniform3fv(this.fishU.uColorA, [0.62, 0.78, 0.9]);
      gl.uniform3fv(this.fishU.uColorB, [0.95, 0.99, 1.0]);
      gl.drawElementsInstanced(gl.TRIANGLES, this.fishCount, gl.UNSIGNED_SHORT, 0, SCHOOL_N);
    }

    // ----- drifting plankton -----
    const n = this.motes.length;
    if (this.pointData.length < n * 6) this.pointData = new Float32Array(n * 6);
    const d = this.pointData;
    let o = 0;
    for (const m of this.motes) {
      const a = m.a + this.t * m.spin;
      const r = R * m.rad;
      d.set(
        [
          center[0] + Math.cos(a) * Math.cos(m.b) * r,
          center[1] + Math.sin(m.b) * r + Math.sin(this.t * 0.4 + m.a) * R * 0.03,
          center[2] + Math.sin(a) * Math.cos(m.b) * r,
          R * 0.012,
          p.alpha,
          0,
        ],
        o
      );
      o += 6;
    }

    const pixPerWorld = H / (2 * TAN_H);
    gl.depthMask(false);
    gl.useProgram(this.moteProg);
    gl.bindVertexArray(this.pointVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
    gl.bufferData(gl.ARRAY_BUFFER, d.subarray(0, o), gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(this.moteU.uProj, false, proj);
    gl.uniform1f(this.moteU.uPixPerWorld, pixPerWorld);
    gl.uniform2f(this.moteU.uRes, W, H);
    gl.uniform1i(this.moteU.uMask, 1);
    gl.uniform1f(this.moteU.uHasMask, hasMask);
    gl.uniform2f(this.moteU.uTexScale, p.texScale[0], p.texScale[1]);
    gl.uniform1f(this.moteU.uMirror, p.mirror ? 1 : 0);
    gl.uniform1f(this.moteU.uHeadZ, center[2]);
    gl.uniform2f(this.moteU.uDomeC, p.headX, p.headY);
    gl.uniform1f(this.moteU.uDomeR, p.headR);
    gl.uniform3f(this.moteU.uColor, 0.82, 1.0, 0.94);
    gl.uniform1f(this.moteU.uGain, 0.45);
    gl.drawArrays(gl.POINTS, 0, o / 6);

    // stash what the bubble pass needs; it runs after the scene is resolved
    this.pending = {
      proj,
      hasMask,
      headZ: center[2],
      alpha: p.alpha,
      pixPerWorld,
      domeC: [p.headX, p.headY] as [number, number],
      domeR: p.headR,
    };
    this.pendingTexScale = p.texScale;
    this.pendingMirror = p.mirror;

    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE0);
  }

  /**
   * Second pass, run once the scene behind the bubbles has been resolved to a
   * texture — each bubble refracts it. Depth still holds the fish, so bubbles
   * behind a fish stay hidden.
   */
  drawBubbles(sceneTex: WebGLTexture) {
    const gl = this.gl;
    if (this.bubbles.length === 0 && this.drops.length === 0) {
      this.restoreState();
      return;
    }
    const W = gl.drawingBufferWidth;
    const H = gl.drawingBufferHeight;

    const need = (this.bubbles.length + this.drops.length) * 6;
    if (this.pointData.length < need) this.pointData = new Float32Array(need);
    const d = this.pointData;
    let o = 0;
    for (const b of this.bubbles) {
      const fade = Math.min(1, (1 - b.age / b.life) * 2.5);
      d.set([b.p[0], b.p[1], b.p[2], b.r * 2, this.pending.alpha * fade, 1], o);
      o += 6;
    }
    // spilled water reuses the bubble material — it refracts, so the drops read
    // as beads of water rather than dots
    for (const b of this.drops) {
      d.set([b.p[0], b.p[1], b.p[2], b.r * 2, this.pending.alpha * Math.min(1, (1.5 - b.age) * 2), 1], o);
      o += 6;
    }

    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(false);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    gl.useProgram(this.bubbleProg);
    gl.bindVertexArray(this.pointVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
    gl.bufferData(gl.ARRAY_BUFFER, d.subarray(0, o), gl.DYNAMIC_DRAW);
    gl.activeTexture(gl.TEXTURE2);
    gl.bindTexture(gl.TEXTURE_2D, sceneTex);
    gl.uniform1i(this.bubbleU.uScene, 2);
    gl.uniformMatrix4fv(this.bubbleU.uProj, false, this.pending.proj);
    gl.uniform1f(this.bubbleU.uPixPerWorld, this.pending.pixPerWorld);
    gl.uniform2f(this.bubbleU.uRes, W, H);
    gl.uniform1i(this.bubbleU.uMask, 1);
    gl.uniform1f(this.bubbleU.uHasMask, this.pending.hasMask);
    gl.uniform2f(this.bubbleU.uTexScale, this.pendingTexScale[0], this.pendingTexScale[1]);
    gl.uniform1f(this.bubbleU.uMirror, this.pendingMirror ? 1 : 0);
    gl.uniform1f(this.bubbleU.uHeadZ, this.pending.headZ);
    gl.uniform2f(this.bubbleU.uDomeC, this.pending.domeC[0], this.pending.domeC[1]);
    gl.uniform1f(this.bubbleU.uDomeR, this.pending.domeR);
    gl.drawArrays(gl.POINTS, 0, o / 6);

    this.restoreState();
  }

  /**
   * A night skyline you tower over, and helicopters circling your head.
   * Towers nearer than the head render in front of you; the far rows fall
   * behind the person mask, which is what sells the scale.
   */
  private drawCity(
    p: SceneParams,
    proj: Float32Array<ArrayBuffer>,
    center: Vec3,
    R: number,
    hasMask: number,
    W: number,
    H: number,
    aspect: number
  ) {
    const gl = this.gl;
    const roar = p.mouthOpen;

    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.CULL_FACE);

    // rebuild the skyline in world units each frame so it tracks the viewport
    const shake = roar * 0.012;
    TOWERS.forEach((tw, i) => {
      const halfH = tw.depth * TAN_H;
      const jitter = shake * Math.sin(this.t * 47 + i * 1.7) * halfH;
      const top = tw.top * halfH + jitter;
      const base = -1.9 * halfH;
      this.towerData.set(
        [
          tw.x * aspect * halfH,
          (top + base) / 2,
          -tw.depth,
          tw.w * aspect * halfH,
          top - base,
          tw.w * aspect * halfH * 0.8,
          tw.seed,
        ],
        i * 7
      );
    });

    gl.useProgram(this.buildingProg);
    gl.bindVertexArray(this.buildingVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buildingBuf);
    gl.bufferData(gl.ARRAY_BUFFER, this.towerData, gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(this.buildingU.uProj, false, proj);
    gl.uniform2f(this.buildingU.uRes, W, H);
    gl.uniform1f(this.buildingU.uTime, p.time);
    gl.uniform1f(this.buildingU.uAlpha, 1);
    gl.uniform1i(this.buildingU.uMask, 1);
    gl.uniform1f(this.buildingU.uHasMask, hasMask);
    gl.uniform2f(this.buildingU.uTexScale, p.texScale[0], p.texScale[1]);
    gl.uniform1f(this.buildingU.uMirror, p.mirror ? 1 : 0);
    gl.uniform1f(this.buildingU.uHeadZ, center[2]);
    gl.uniform2f(this.buildingU.uDomeC, 0, 0);
    gl.uniform1f(this.buildingU.uDomeR, 0);
    gl.drawElementsInstanced(gl.TRIANGLES, this.buildingCount, gl.UNSIGNED_SHORT, 0, TOWERS.length);

    // helicopters hold a nervous orbit, and break formation when you roar
    gl.useProgram(this.heliProg);
    gl.bindVertexArray(this.heliVao);
    gl.uniformMatrix4fv(this.heliU.uProj, false, proj);
    gl.uniform2f(this.heliU.uRes, W, H);
    gl.uniform1f(this.heliU.uTime, p.time);
    gl.uniform1f(this.heliU.uAlpha, p.alpha);
    gl.uniform1i(this.heliU.uMask, 1);
    gl.uniform1f(this.heliU.uHasMask, hasMask);
    gl.uniform2f(this.heliU.uTexScale, p.texScale[0], p.texScale[1]);
    gl.uniform1f(this.heliU.uMirror, p.mirror ? 1 : 0);
    gl.uniform1f(this.heliU.uHeadZ, center[2]);
    gl.uniform1f(this.heliU.uSpin, p.time * 34);
    gl.uniform2f(this.heliU.uDomeC, 0, 0);
    gl.uniform1f(this.heliU.uDomeR, 0);

    for (let i = 0; i < 5; i++) {
      const th = this.t * (0.5 + i * 0.06) + i * 1.32;
      const flee = 1 + roar * 0.55;
      const rad = R * (2.4 + i * 0.22) * flee;
      const pos: Vec3 = [
        center[0] + Math.cos(th) * rad,
        center[1] + R * (0.5 + 0.42 * Math.sin(th * 1.7 + i)) + roar * R * 0.5,
        center[2] + Math.sin(th) * rad * 0.75,
      ];
      const fwd = norm([-Math.sin(th), 0.05 * Math.cos(th * 2.0), Math.cos(th) * 0.75]);
      const side = norm(cross(fwd, [0, 1, 0]));
      const up = norm(cross(side, fwd));
      // nose down, banked into the turn — and harder when fleeing
      const bank = 0.5 + roar * 0.5;
      const cb = Math.cos(bank), sb = Math.sin(bank);
      const upB: Vec3 = [
        up[0] * cb + side[0] * sb,
        up[1] * cb + side[1] * sb,
        up[2] * cb + side[2] * sb,
      ];
      const sideB: Vec3 = [
        side[0] * cb - up[0] * sb,
        side[1] * cb - up[1] * sb,
        side[2] * cb - up[2] * sb,
      ];
      gl.uniform1f(this.heliU.uBlink, Math.sin(p.time * 6 + i * 2.1) > 0.4 ? 1 : 0.05);
      gl.uniformMatrix4fv(this.heliU.uModel, false, frameMatrix(fwd, upB, sideB, R * 0.62, pos));
      gl.drawElements(gl.TRIANGLES, this.heliCount, gl.UNSIGNED_SHORT, 0);
    }

    // embers and dust hanging in the air
    const need = this.motes.length * 6;
    if (this.pointData.length < need) this.pointData = new Float32Array(need);
    const d = this.pointData;
    let o = 0;
    for (const m of this.motes) {
      const a = m.a + this.t * m.spin * 0.4;
      const rise = ((this.t * 0.12 + m.rad) % 2) - 1;
      d.set(
        [
          center[0] + Math.cos(a) * m.rad * R * 4.0,
          center[1] + rise * R * 5.0,
          center[2] + Math.sin(a) * m.rad * R * 2.0,
          R * 0.02,
          p.alpha * 0.7,
          0,
        ],
        o
      );
      o += 6;
    }

    gl.depthMask(false);
    gl.useProgram(this.moteProg);
    gl.bindVertexArray(this.pointVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
    gl.bufferData(gl.ARRAY_BUFFER, d.subarray(0, o), gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(this.moteU.uProj, false, proj);
    gl.uniform1f(this.moteU.uPixPerWorld, H / (2 * TAN_H));
    gl.uniform2f(this.moteU.uRes, W, H);
    gl.uniform1i(this.moteU.uMask, 1);
    gl.uniform1f(this.moteU.uHasMask, hasMask);
    gl.uniform2f(this.moteU.uTexScale, p.texScale[0], p.texScale[1]);
    gl.uniform1f(this.moteU.uMirror, p.mirror ? 1 : 0);
    gl.uniform1f(this.moteU.uHeadZ, center[2]);
    gl.uniform2f(this.moteU.uDomeC, 0, 0);
    gl.uniform1f(this.moteU.uDomeR, 0);
    gl.uniform3f(this.moteU.uColor, 1.0, 0.62, 0.28);
    gl.uniform1f(this.moteU.uGain, 0.9);
    gl.drawArrays(gl.POINTS, 0, o / 6);

    this.restoreState();
  }

  /** A saucer hovering above the head, with debris spiralling up the beam. */
  private drawSaucer(
    p: SceneParams,
    proj: Float32Array<ArrayBuffer>,
    center: Vec3,
    R: number,
    hasMask: number,
    W: number,
    H: number
  ) {
    const gl = this.gl;
    const apex = BEAM_APEX;

    gl.enable(gl.DEPTH_TEST);
    gl.depthMask(true);
    gl.clear(gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    gl.disable(gl.CULL_FACE);

    // hovering: a slow bob and a lazy tilt as it holds position
    const bob = Math.sin(this.t * 0.9) * R * 0.12;
    const tilt = Math.sin(this.t * 0.5) * 0.12;
    const pos: Vec3 = [center[0], center[1] + R * apex + bob, center[2] - R * 0.4];
    const fwd: Vec3 = [Math.cos(this.t * 0.35), 0, Math.sin(this.t * 0.35)];
    const up: Vec3 = norm([Math.sin(tilt) * 0.5, 1, Math.cos(tilt) * 0.2]);
    const side = norm(cross(fwd, up));

    gl.useProgram(this.saucerProg);
    gl.bindVertexArray(this.saucerVao);
    gl.uniformMatrix4fv(this.saucerU.uProj, false, proj);
    gl.uniformMatrix4fv(
      this.saucerU.uModel,
      false,
      frameMatrix(fwd, up, side, R * 1.7, pos)
    );
    gl.uniform2f(this.saucerU.uRes, W, H);
    gl.uniform1f(this.saucerU.uTime, p.time);
    gl.uniform1f(this.saucerU.uAlpha, p.alpha);
    gl.drawElements(gl.TRIANGLES, this.saucerCount, gl.UNSIGNED_SHORT, 0);

    // debris caught in the beam, funnelling inward as it rises
    const need = this.debris.length * 6;
    if (this.pointData.length < need) this.pointData = new Float32Array(need);
    const d = this.pointData;
    let o = 0;
    for (const b of this.debris) {
      b.y += b.rise * p.dt;
      b.ang += b.spin * p.dt;
      if (b.y > 1) {
        b.y = 0;
        b.rad = 0.2 + Math.random() * 1.1;
      }
      const funnel = 1 - b.y * 0.75;
      const rad = b.rad * R * funnel;
      d.set(
        [
          center[0] + Math.cos(b.ang) * rad,
          center[1] + b.y * apex * R,
          center[2] + Math.sin(b.ang) * rad * 0.6,
          R * 0.05,
          p.alpha * Math.sin(b.y * Math.PI),
          0,
        ],
        o
      );
      o += 6;
    }

    gl.depthMask(false);
    gl.useProgram(this.moteProg);
    gl.bindVertexArray(this.pointVao);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.pointBuf);
    gl.bufferData(gl.ARRAY_BUFFER, d.subarray(0, o), gl.DYNAMIC_DRAW);
    gl.uniformMatrix4fv(this.moteU.uProj, false, proj);
    gl.uniform1f(this.moteU.uPixPerWorld, H / (2 * TAN_H));
    gl.uniform2f(this.moteU.uRes, W, H);
    gl.uniform1i(this.moteU.uMask, 1);
    gl.uniform1f(this.moteU.uHasMask, hasMask);
    gl.uniform2f(this.moteU.uTexScale, p.texScale[0], p.texScale[1]);
    gl.uniform1f(this.moteU.uMirror, p.mirror ? 1 : 0);
    gl.uniform1f(this.moteU.uHeadZ, center[2]);
    gl.uniform2f(this.moteU.uDomeC, 0, 0);
    gl.uniform1f(this.moteU.uDomeR, 0);
    gl.uniform3f(this.moteU.uColor, 0.55, 1.0, 0.65);
    gl.uniform1f(this.moteU.uGain, 1.4);
    gl.drawArrays(gl.POINTS, 0, o / 6);

    this.restoreState();
  }

  /** Live particle counts, for the ?stats readout. */
  debug() {
    return { drops: this.drops.length, bubbles: this.bubbles.length };
  }

  /** Leave the pipeline how the fullscreen quad pass expects to find it. */
  private restoreState() {
    const gl = this.gl;
    gl.bindVertexArray(null);
    gl.depthMask(true);
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.activeTexture(gl.TEXTURE0);
  }
}
