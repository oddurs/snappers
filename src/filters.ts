import {
  WATERLINE,
  BEAM_APEX,
  BOWL_ETA,
  BOWL_THICK,
  BOWL_OPEN_Y,
  BOWL_OPEN_R,
  BOWL_OPEN_SQ,
  BOWL_BED,
} from "./scene3d";

// Each filter is a concept, not a colour tweak: a scene with its own technique.
// Every one implements `vec4 filterFrag(vec2 uv)` against the prelude in gl.ts.
//   face  — needs face landmarks (uFace/uMouth/uEyes)
//   mask  — needs person segmentation (personAt)
//   scene — which 3D pass draws on top
//   headScale — uFaceR multiplier the 3D pass should treat as its unit radius

export type SceneMode = "fish" | "saucer" | "city";

export interface Filter {
  id: string;
  name: string;
  emoji: string;
  face?: boolean;
  mask?: boolean;
  scene?: SceneMode;
  headScale?: number;
  body: string;
}

export const FILTERS: Filter[] = [
  {
    id: "none",
    name: "plain",
    emoji: "🙂",
    body: `
vec4 filterFrag(vec2 uv) { return sampleVid(uv); }
`,
  },

  // ---------------------------------------------------------------------
  // FISHTANK — a glass bowl of water over your head, with fish living in it.
  // Ray-traced sphere refraction with dispersion, a rippling waterline, and
  // caustics dancing over whatever is under the surface.
  // ---------------------------------------------------------------------
  {
    id: "fishtank",
    name: "fishtank",
    emoji: "🐠",
    face: true,
    mask: true,
    scene: "fish",
    headScale: 2.1,
    body: `
// Gravel settled in the bottom of the bowl — it rides up the curve at the
// sides, the way it does in a round vessel — with kelp rooted in it.
vec3 bedAndKelp(vec2 cp, vec3 col, float inWater) {
  float bedTop = ${BOWL_BED.toFixed(2)} + 0.42 * cp.x * cp.x
               + 0.035 * noise21(vec2(cp.x * 9.0, 0.0));
  float bed = smoothstep(bedTop, bedTop - 0.05, cp.y) * inWater;
  if (bed > 0.001) {
    // pebbles: cheap cellular shading so it isn't a flat band
    vec2 g = cp * vec2(26.0, 26.0);
    float pebble = noise21(floor(g) + 0.5);
    vec3 grit = mix(vec3(0.12, 0.16, 0.19), vec3(0.42, 0.44, 0.40), pebble);
    grit *= 0.7 + 0.5 * noise21(g * 2.0);
    col = mix(col, grit, bed * 0.92);
  }
  for (int i = 0; i < 3; i++) {
    float fi = float(i);
    float root = -0.30 + fi * 0.30;
    float rootTop = ${BOWL_BED.toFixed(2)} + 0.42 * root * root;
    float h = 0.68 + 0.16 * fi;
    float t = clamp((cp.y - (rootTop - 0.04)) / h, 0.0, 1.0);
    float sway = sin(uTime * 1.1 + fi * 2.0 + t * 2.6) * 0.10 * t * t;
    float w = 0.030 * (1.0 - t * 0.75);
    float blade = smoothstep(w, w * 0.25, abs(cp.x - (root + sway)));
    blade *= step(0.0, t) * (1.0 - step(1.0, t)) * inWater;
    col = mix(col, mix(vec3(0.05, 0.34, 0.16), vec3(0.24, 0.72, 0.34), t), blade * 0.85);
  }
  return col;
}

vec4 filterFrag(vec2 uv) {
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  vec2 p = (uv - uFace) * asp;
  float R = uFaceR * 2.1;
  float d2 = dot(p, p);
  if (uFaceOn < 0.01 || d2 >= R * R) return sampleVid(uv);

  float k = sqrt(d2) / R;
  vec2 cp = p / R;
  vec3 N = normalize(vec3(p, sqrt(max(0.0, R * R - d2))));
  vec3 V = vec3(0.0, 0.0, 1.0);
  vec3 I = -V;

  // The bowl opens at the top. Inside that ellipse you are looking in through
  // the hole, so there is no front glass to bend the light.
  float ox = cp.x / ${BOWL_OPEN_R.toFixed(2)};
  float oy = (cp.y - ${BOWL_OPEN_Y.toFixed(2)}) / ${BOWL_OPEN_SQ.toFixed(2)};
  float hd = length(vec2(ox, oy));
  float hole = smoothstep(1.03, 0.94, hd);
  float lensAmt = 1.0 - hole * 0.85;

  // Snell's law, slightly different index per channel -> chromatic fringing
  float eta = mix(1.0, ${BOWL_ETA.toFixed(3)}, uFaceOn * lensAmt);
  float thick = R * ${BOWL_THICK.toFixed(2)};
  vec3 Tr = refract(I, N, eta * 0.993);
  vec3 Tg = refract(I, N, eta);
  vec3 Tb = refract(I, N, eta * 1.007);
  vec2 wob = 0.004 * (1.0 - k) *
    vec2(sin(uTime * 2.2 + uv.y * 34.0), cos(uTime * 1.8 + uv.x * 34.0));
  vec2 orr = Tr.xy * (thick / max(0.35, -Tr.z)) / asp + wob;
  vec2 og  = Tg.xy * (thick / max(0.35, -Tg.z)) / asp + wob;
  vec2 ob  = Tb.xy * (thick / max(0.35, -Tb.z)) / asp + wob;

  vec3 col = vec3(
    sampleVid(uv + orr).r,
    sampleVid(uv + og).g,
    sampleVid(uv + ob).b
  );

  // Water surface, sloshing: uSlosh carries the spring-damped tilt from your
  // head movement, so the line lags a turn and rocks back after you stop.
  float surf = ${WATERLINE.toFixed(2)} + uSlosh.x * cp.x * 1.15 + uSlosh.y
             + 0.030 * sin(cp.x * 7.0 + uTime * 1.3)
             + 0.016 * sin(cp.x * 13.0 - uTime * 2.1)
             + abs(uSlosh.x) * 0.09 * sin(cp.x * 17.0 - uTime * 5.0);
  float below = smoothstep(surf + 0.015, surf - 0.015, cp.y);

  // faint mirror of the scene in the underside of the surface
  float nearSurf = exp(-max(0.0, surf - cp.y) / 0.07) * 0.3 * below;
  vec2 ruv = vec2(uv.x, uFace.y + R * (2.0 * surf - cp.y)) + og;
  col = mix(col, sampleVid(ruv).rgb * vec3(0.7, 0.9, 1.0), nearSurf);

  float wet = below;
  col = mix(col, vec3(0.30, 0.68, 0.75), uFaceOn * 0.16 * (0.55 + 0.45 * k) * wet);

  float ca = caustics(cp * 1.5 + vec2(0.0, uTime * 0.03), uTime);
  col += ca * vec3(0.5, 1.0, 1.05) * 0.42 * uFaceOn * wet *
         (0.4 + 0.6 * smoothstep(-0.5, 0.9, cp.y));

  float shaft = pow(max(0.0, 0.5 + 0.5 * sin((cp.x * 3.0 - cp.y * 1.1) * 5.0 + uTime * 0.5)), 7.0);
  col += shaft * wet * smoothstep(-0.3, 1.0, cp.y) * (1.0 - 0.6 * k) *
         vec3(0.4, 0.8, 0.85) * 0.25;

  col = bedAndKelp(cp, col, wet);

  col += exp(-pow((cp.y - surf) / 0.022, 2.0)) * vec3(0.55, 0.92, 1.0) * 0.8 * uFaceOn;

  // Through the opening: air above the waterline shows the shadowed inner back
  // wall, and the surface itself catches the light as a bright elliptical sheet.
  float air = hole * smoothstep(surf - 0.02, surf + 0.07, cp.y);
  col = mix(col, col * vec3(0.30, 0.44, 0.5) + vec3(0.015, 0.045, 0.055), air * 0.85);
  col += hole * exp(-pow((cp.y - surf) / 0.055, 2.0)) * vec3(0.45, 0.85, 1.0) * 0.75;

  // Fresnel: the glass turns mirror-like at grazing angles
  float fres = pow(1.0 - max(dot(N, V), 0.0), 4.0);
  vec3 sky = mix(vec3(0.08, 0.22, 0.32), vec3(0.72, 0.9, 1.0), 0.5 + 0.5 * N.y);
  col = mix(col, sky, fres * 0.5 * uFaceOn);

  vec3 H1 = normalize(normalize(vec3(-0.55, 0.6, 0.58)) + V);
  vec3 H2 = normalize(normalize(vec3(0.5, -0.45, 0.7)) + V);
  col += uFaceOn * pow(max(dot(N, H1), 0.0), 120.0) * 2.2;
  col += uFaceOn * pow(max(dot(N, H2), 0.0), 90.0) * vec3(0.6, 0.9, 1.0) * 0.9;

  // Glass has thickness: an inner wall just inside the outer one, with the
  // green-dark body of the glass between them and a bright bead on each edge.
  float outerEdge = smoothstep(0.955, 0.995, k) * (1.0 - smoothstep(0.995, 1.0, k));
  float innerEdge = smoothstep(0.885, 0.925, k) * (1.0 - smoothstep(0.925, 0.955, k));
  float wall = smoothstep(0.90, 0.955, k) * (1.0 - smoothstep(0.99, 1.0, k));
  col = mix(col, vec3(0.06, 0.20, 0.22), wall * 0.55);
  col += (outerEdge * 1.5 + innerEdge * 0.7) * vec3(0.55, 0.88, 1.0);

  // The rolled glass lip around the opening. The near arc (the front of the
  // ellipse) catches far more light than the far arc behind the water.
  float lip = exp(-pow((hd - 1.0) / 0.075, 2.0));
  float nearArc = smoothstep(-0.1, -1.0, oy);
  col = mix(col, vec3(0.09, 0.25, 0.29), lip * 0.4);
  col += lip * vec3(0.6, 0.92, 1.0) * (0.35 + 1.15 * nearArc);

  // water heaping up against the lip on the side it is sloshing toward
  float heap = clamp(abs(uSlosh.x) * 3.4 - 0.2, 0.0, 1.0);
  float atLip = lip * nearArc * smoothstep(0.0, 0.55, cp.x * sign(uSlosh.x + 1e-5));
  col += atLip * heap * vec3(0.5, 0.9, 1.0) * 1.6;

  return vec4(mix(sampleVid(uv).rgb, col, smoothstep(1.0, 0.985, k)), 1.0);
}
`,
  },

  // ---------------------------------------------------------------------
  // ABDUCTED — a saucer hovers overhead and a tractor beam has you. Night
  // grade, a volumetric cone of light with drifting dust, and your head
  // stretched up toward the ship.
  // ---------------------------------------------------------------------
  {
    id: "abducted",
    name: "abducted",
    emoji: "👽",
    face: true,
    mask: true,
    scene: "saucer",
    headScale: 1.0,
    body: `
vec4 filterFrag(vec2 uv) {
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);

  // being pulled: the head lifts and swells toward the ship
  vec2 wuv = uv;
  vec2 dv = (uv - uFace) * asp;
  float pull = exp(-dot(dv, dv) / max(uFaceR * uFaceR * 2.4, 1e-5)) * uFaceOn;
  wuv.y -= pull * uFaceR * 0.20;
  wuv = bulgeAt(wuv, uFace, uFaceR * 1.7, 0.14 * uFaceOn);

  vec3 base = sampleVid(wuv).rgb;

  // deep night: drained, cold, and dark
  vec3 col = mix(vec3(luma(base)), base, 0.55) * 0.40;
  col = mix(col, vec3(0.02, 0.04, 0.10), 0.45);

  // beam cone, measured in face radii from the face centre
  vec2 q = (uv - uFace) * asp / max(uFaceR, 1e-4);
  float apex = ${BEAM_APEX.toFixed(2)};
  float drop = max(0.0, apex - q.y);
  float halfW = 0.30 + drop * 0.52;
  float edge = 1.0 - smoothstep(halfW * 0.55, halfW, abs(q.x));
  float cone = edge * step(q.y, apex) * smoothstep(-5.0, -0.8, q.y);

  // shafts and floating dust inside the cone
  float shafts = 0.55 + 0.45 * sin(q.x * 6.0 / max(halfW, 0.25) + uTime * 1.6);
  float dust = fbm(vec2(q.x * 2.6, q.y * 1.8 - uTime * 1.4));
  float beam = cone * (0.45 + 0.55 * shafts) * (0.55 + 0.7 * dust) * uFaceOn;

  // haze fills the air, but thins over the subject so they stay readable
  float who = personAt(uv);
  col += beam * (1.0 - who * 0.7) * vec3(0.35, 1.0, 0.5) * 0.45;
  col += base * beam * vec3(0.25, 0.8, 0.35) * 1.0;

  // the beam catches their outline
  float rim = abs(who - personAt(uv + vec2(0.004, 0.0))) +
              abs(who - personAt(uv + vec2(0.0, 0.004)));
  col += rim * cone * vec3(0.45, 1.0, 0.55) * 5.0;

  // stars in the darkest parts of the sky
  float star = pow(noise21(uv * 220.0), 40.0) * 22.0;
  col += star * smoothstep(0.35, 0.0, luma(base)) * (1.0 - cone) * vec3(0.8, 0.9, 1.0);

  return vec4(col, 1.0);
}
`,
  },

  // ---------------------------------------------------------------------
  // KAIJU — you are three hundred feet tall. A night skyline sits at your
  // shoulders, searchlights hunt the sky, helicopters circle your head, and
  // opening your mouth roars: the ground shakes, shockwaves ripple out, the
  // lights snap onto you and the choppers break formation.
  // ---------------------------------------------------------------------
  {
    id: "kaiju",
    name: "kaiju",
    emoji: "🦖",
    face: true,
    mask: true,
    scene: "city",
    headScale: 1.0,
    body: `
vec4 filterFrag(vec2 uv) {
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  float roar = smoothstep(0.12, 0.55, uMouthOpen) * uFaceOn;

  // the roar shakes the camera and pushes shockwave rings out of your mouth
  vec2 suv = uv;
  suv += (vec2(noise21(vec2(uTime * 43.0, 3.0)),
               noise21(vec2(7.0, uTime * 51.0))) - 0.5) * 0.014 * roar;
  vec2 md = (uv - uMouth) * asp;
  float mdist = length(md);
  float ring = fract(uTime * 0.7);
  float wave = exp(-pow((mdist - ring * 1.5) / 0.05, 2.0)) * (1.0 - ring);
  suv += normalize(md + 1e-6) * wave * roar * 0.035 / asp;

  vec3 src = sampleVid(suv).rgb;

  // night: cold, drained, and dark enough for the city to be the light source
  vec3 col = mix(vec3(luma(src)), src, 0.5) * 0.34;
  col = mix(col, vec3(0.04, 0.06, 0.12), 0.45);

  // sodium glow washing up from the streets below
  float ground = smoothstep(0.62, -0.05, uv.y);
  col += src * vec3(1.0, 0.5, 0.18) * ground * 0.55;
  col += vec3(0.55, 0.24, 0.07) * ground * 0.16;

  // searchlights sweeping the sky, snapping to you the moment you roar
  vec2 toFace = normalize((uFace - vec2(0.5, -0.05)) * asp);
  float lock = atan(toFace.y, toFace.x);
  float lit = 0.0;
  for (int i = 0; i < 3; i++) {
    float fi = float(i);
    vec2 o = vec2(0.14 + fi * 0.36, -0.06);
    vec2 dv = (uv - o) * asp;
    float dist = length(dv);
    float sweep = 1.35 + sin(uTime * (0.42 + fi * 0.11) + fi * 2.3) * 0.5;
    float ang = mix(sweep, lock, roar * 0.92);
    float align = max(0.0, dot(normalize(dv + 1e-6), vec2(cos(ang), sin(ang))));
    // very tight cone, and masked near the lamp itself — the direction term is
    // meaningless at the origin and would otherwise bloom into a wide wedge
    float beam = pow(align, 1400.0) * exp(-dist * 1.5) * smoothstep(0.0, 0.18, dist);
    beam *= 0.55 + 0.65 * fbm(vec2(dist * 5.0 - uTime * 0.7, fi * 17.0));
    lit += beam;
  }
  col += lit * vec3(0.78, 0.88, 1.0) * 0.55;  // the shaft itself
  col += src * lit * vec3(0.7, 0.8, 1.0) * 1.1; // and what it catches

  // your silhouette burns against the skyline
  float who = personAt(uv);
  float edge = abs(who - personAt(uv + vec2(0.005, 0.0))) +
               abs(who - personAt(uv + vec2(0.0, 0.005)));
  col += edge * vec3(1.0, 0.52, 0.16) * 2.6 * (0.5 + 0.5 * ground);
  col += edge * vec3(0.6, 0.8, 1.0) * lit * 4.0;

  // furnace glow in your throat, and the shockwave leaving it
  col += exp(-pow(mdist / max(uFaceR * 0.42, 1e-4), 2.0)) * vec3(2.4, 0.75, 0.15) * roar;
  col += wave * roar * vec3(1.0, 0.55, 0.2) * 1.4;

  return vec4(col, 1.0);
}
`,
  },

  // ---------------------------------------------------------------------
  // GHOST — segmentation turns you into a spectre: the world shows through
  // your body, your silhouette burns, and wisps peel upward off your outline.
  // ---------------------------------------------------------------------
  {
    id: "ghost",
    name: "ghost",
    emoji: "👻",
    face: true,
    mask: true,
    body: `
float spectre(vec2 uv) {
  float m = personAt(uv);
  if (uHasMask < 0.5) {
    // before segmentation loads, fall back to a soft disc on the face
    vec2 d = (uv - uFace) * vec2(uRes.x / uRes.y, 1.0);
    m = smoothstep(uFaceR * 1.9, uFaceR * 0.8, length(d)) * uFaceOn;
  }
  return m;
}

vec4 filterFrag(vec2 uv) {
  vec3 src = sampleVid(uv).rgb;
  float m = spectre(uv);

  // a cold, drained world for the ghost to haunt
  vec3 world = mix(vec3(luma(src)), src, 0.4) * 0.5;
  world = mix(world, vec3(0.03, 0.07, 0.11), 0.45);

  // rising noise eats into the body so it never looks like a cutout
  float n = fbm(uv * vec2(7.0, 4.5) + vec2(0.0, -uTime * 0.55));
  float wisp = smoothstep(0.12, 0.85, m + n * 0.5 - 0.32);

  vec3 spectral = vec3(0.42, 0.98, 0.86);
  vec3 inner = mix(world, vec3(luma(src)) * spectral * 1.25, 0.8);
  vec3 col = mix(world, inner, wisp * 0.9);

  // burning silhouette: the mask gradient is the outline
  float e = abs(m - spectre(uv + vec2(0.005, 0.0))) +
            abs(m - spectre(uv + vec2(0.0, 0.005)));
  col += spectral * e * 7.0 * (0.55 + 0.45 * n);

  // wisps peeling off the top of the outline
  float above = smoothstep(0.03, 0.4, spectre(uv - vec2(0.0, 0.07)) - m);
  col += spectral * above * pow(n, 1.6) * 1.6;

  // eyes catch the light even when the rest of you doesn't
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  float e0 = smoothstep(uFaceR * 0.30, 0.0, length((uv - uEyes.xy) * asp));
  float e1 = smoothstep(uFaceR * 0.30, 0.0, length((uv - uEyes.zw) * asp));
  col += (e0 + e1) * spectral * 1.8 * uFaceOn;

  return vec4(col, 1.0);
}
`,
  },

  // ---------------------------------------------------------------------
  // CHROME — material replacement. A normal is estimated from image
  // luminance, then the whole world is re-lit as poured liquid metal in a
  // studio environment. Nothing of the original colour survives.
  // ---------------------------------------------------------------------
  {
    id: "chrome",
    name: "chrome",
    emoji: "🪞",
    body: `
vec3 studio(vec3 r) {
  vec3 c = mix(vec3(0.05, 0.06, 0.09), vec3(0.80, 0.88, 1.0),
               smoothstep(-0.30, 0.40, r.y));
  // warm horizon band
  c += vec3(1.0, 0.72, 0.45) * exp(-abs(r.y) * 8.0) * 0.5;
  // key light, blown out so the bloom pass turns it into glare
  c += vec3(3.4) * pow(max(0.0, dot(r, normalize(vec3(-0.42, 0.55, 0.72)))), 200.0);
  // cool fill strip from the other side
  c += vec3(0.25, 0.55, 1.0) *
       pow(max(0.0, dot(r, normalize(vec3(0.75, -0.15, 0.65)))), 30.0) * 0.55;
  return c;
}

vec4 filterFrag(vec2 uv) {
  vec2 px = 1.7 / uRes;
  float l  = luma(sampleVid(uv).rgb);
  float lx = luma(sampleVid(uv + vec2(px.x, 0.0)).rgb) -
             luma(sampleVid(uv - vec2(px.x, 0.0)).rgb);
  float ly = luma(sampleVid(uv + vec2(0.0, px.y)).rgb) -
             luma(sampleVid(uv - vec2(0.0, px.y)).rgb);

  // treat image brightness as a heightfield and read a surface normal off it
  vec3 N = normalize(vec3(-lx * 7.0, -ly * 7.0, 0.62));
  // slow molten flow so the metal never looks like a still photo
  N = normalize(N + 0.09 * vec3(sin(uv.y * 14.0 + uTime * 1.1),
                                cos(uv.x * 12.0 - uTime * 0.9), 0.0));

  vec3 R = reflect(vec3(0.0, 0.0, -1.0), N);
  float fres = pow(1.0 - clamp(N.z, 0.0, 1.0), 3.0);
  vec3 col = studio(R) * (0.6 + 0.5 * fres);

  // let the underlying form read through as thickness, not colour
  col *= 0.62 + 0.6 * l;
  return vec4(col, 1.0);
}
`,
  },
];
