// Minimal WebGL2 pipeline: video frame -> fullscreen quad -> per-filter fragment shader.

const VERT = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

// Shared prelude every filter body is compiled against.
// Filters implement: vec4 filterFrag(vec2 uv)
const PRELUDE = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uTex;
uniform vec2 uRes;       // canvas resolution (px)
uniform vec2 uTexScale;  // cover-fit crop of the video texture
uniform float uTime;     // seconds
uniform float uMirror;   // 1 = front camera (mirrored)
uniform vec2 uFace;      // face center, canvas uv (y up)
uniform float uFaceR;    // face half-height, canvas uv y units
uniform float uFaceOn;   // 0..1 face-tracking confidence fade
uniform vec2 uMouth;     // mouth center, canvas uv (y up)
uniform float uMouthOpen;// 0..1 jaw-open amount
uniform vec4 uEyes;      // eye centers: (x0, y0, x1, y1), canvas uv (y up)
uniform float uTestCard; // dev aid: swap the camera for a calibration grid
uniform vec2 uSlosh;     // water tilt (x) and bob (y), lagging your head
uniform sampler2D uMask; // person segmentation, alpha = confidence
uniform float uHasMask;

// Person confidence at a canvas-uv point (0 when segmentation isn't running).
float personAt(vec2 uv) {
  if (uHasMask < 0.5) return 0.0;
  if (uMirror > 0.5) uv.x = 1.0 - uv.x;
  uv = (uv - 0.5) * uTexScale + 0.5;
  if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) return 0.0;
  return texture(uMask, uv).a;
}

// Grid + rings, so lens distortion is readable without a real face in frame.
vec3 testCard(vec2 uv) {
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  vec2 g = uv * asp * 12.0;
  vec2 f = fract(g);
  vec3 base = mix(vec3(0.06, 0.09, 0.13), vec3(0.82, 0.86, 0.92),
                  mod(floor(g.x) + floor(g.y), 2.0));
  float line = min(min(f.x, f.y), min(1.0 - f.x, 1.0 - f.y));
  base = mix(vec3(1.0, 0.45, 0.15), base, smoothstep(0.0, 0.05, line));
  float ring = abs(fract(length((uv - 0.5) * asp) * 8.0) - 0.5);
  base = mix(vec3(0.2, 0.95, 0.7), base, smoothstep(0.0, 0.06, ring));
  return base;
}

vec4 sampleVid(vec2 uv) {
  if (uMirror > 0.5) uv.x = 1.0 - uv.x;
  if (uTestCard > 0.5) return vec4(testCard(uv), 1.0);
  uv = (uv - 0.5) * uTexScale + 0.5;
  return texture(uTex, clamp(uv, 0.001, 0.999));
}

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

float hash21(vec2 p) {
  return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453);
}

float noise21(vec2 p) {
  vec2 i = floor(p), f = fract(p);
  f = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x),
    mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x),
    f.y
  );
}

float fbm(vec2 p) {
  float v = 0.0, a = 0.5;
  for (int i = 0; i < 4; i++) {
    v += a * noise21(p);
    p *= 2.02;
    a *= 0.5;
  }
  return v;
}

// Animated caustic web: layered rotating sine lattices, sharpened. Cheap
// stand-in for real photon caustics and it reads correctly in motion.
float caustics(vec2 p, float t) {
  float v = 0.0;
  for (int i = 0; i < 3; i++) {
    float a = float(i) * 2.1 + t * 0.25;
    float c = cos(a), s = sin(a);
    vec2 q = mat2(c, -s, s, c) * p * (5.0 + float(i) * 3.0);
    v += abs(sin(q.x + t * 1.4) * cos(q.y - t * 1.0));
  }
  return pow(max(0.0, 1.0 - v / 3.0), 4.0);
}

// Spherical warp around c with radius R (canvas-uv y units).
// k > 0 magnifies (bulge), k < 0 shrinks (pinch).
vec2 bulgeAt(vec2 uv, vec2 c, float R, float k) {
  vec2 asp = vec2(uRes.x / uRes.y, 1.0);
  vec2 p = (uv - c) * asp;
  float d = length(p);
  if (d < R && R > 0.0) {
    float t = d / R;
    p *= mix(1.0 - k, 1.0, pow(t, 1.6));
  }
  return c + p / asp;
}
`;

const MAIN = `
void main() { outColor = filterFrag(vUv); }
`;

export interface FaceUniform {
  x: number; // canvas uv, y-up
  y: number;
  r: number;
  on: number; // 0..1
  mouthX: number;
  mouthY: number;
  mouthOpen: number;
  eyes: [number, number, number, number];
}

interface CompiledProgram {
  prog: WebGLProgram;
  locs: Record<string, WebGLUniformLocation | null>;
}

export class GLRenderer {
  gl: WebGL2RenderingContext;
  texScale: [number, number] = [1, 1];
  private programs = new Map<string, CompiledProgram>();
  private tex: WebGLTexture;
  private vao: WebGLVertexArrayObject;
  private maskVersion = -1;
  /** Person mask, kept on texture unit 1 and shared with the 3D pass. */
  maskTex: WebGLTexture;
  hasMask = false;
  canvas: HTMLCanvasElement;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl2", {
      antialias: false,
      preserveDrawingBuffer: true, // needed for photo capture
    });
    if (!gl) throw new Error("WebGL2 not supported");
    this.gl = gl;

    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(
      gl.ARRAY_BUFFER,
      new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]),
      gl.STATIC_DRAW
    );
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    const mkTex = () => {
      const t = gl.createTexture()!;
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      return t;
    };
    this.tex = mkTex();
    this.maskTex = mkTex();
  }

  /** Upload the person mask to unit 1; pass null when segmentation is off. */
  uploadMask(canvas: HTMLCanvasElement | null, version: number) {
    const gl = this.gl;
    this.hasMask = !!canvas;
    if (!canvas) return;
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.maskTex);
    if (version !== this.maskVersion) {
      this.maskVersion = version;
      gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, canvas);
    }
    gl.activeTexture(gl.TEXTURE0);
  }

  private compile(type: number, src: string): WebGLShader {
    const gl = this.gl;
    const sh = gl.createShader(type)!;
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      throw new Error(`Shader compile error: ${gl.getShaderInfoLog(sh)}`);
    }
    return sh;
  }

  private program(id: string, body: string): CompiledProgram {
    const cached = this.programs.get(id);
    if (cached) return cached;

    const gl = this.gl;
    const prog = gl.createProgram()!;
    gl.attachShader(prog, this.compile(gl.VERTEX_SHADER, VERT));
    gl.attachShader(prog, this.compile(gl.FRAGMENT_SHADER, PRELUDE + body + MAIN));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
      throw new Error(`Program link error [${id}]: ${gl.getProgramInfoLog(prog)}`);
    }

    const locs: CompiledProgram["locs"] = {};
    for (const name of ["uTex", "uRes", "uTexScale", "uTime", "uMirror", "uFace", "uFaceR", "uFaceOn", "uMouth", "uMouthOpen", "uEyes", "uTestCard", "uMask", "uHasMask", "uSlosh"]) {
      locs[name] = gl.getUniformLocation(prog, name);
    }
    const compiled = { prog, locs };
    this.programs.set(id, compiled);
    return compiled;
  }

  resize(cssW: number, cssH: number, dpr: number) {
    const w = Math.round(cssW * dpr);
    const h = Math.round(cssH * dpr);
    if (this.canvas.width !== w || this.canvas.height !== h) {
      this.canvas.width = w;
      this.canvas.height = h;
      this.gl.viewport(0, 0, w, h);
    }
  }

  draw(
    video: HTMLVideoElement,
    filterId: string,
    filterBody: string,
    opts: {
      time: number;
      mirror: boolean;
      face: FaceUniform;
      testCard?: boolean;
      slosh?: [number, number];
    }
  ) {
    const gl = this.gl;
    const { canvas } = this;
    if (video.readyState < 2 || video.videoWidth === 0) return;

    const canvasAspect = canvas.width / canvas.height;
    const videoAspect = video.videoWidth / video.videoHeight;
    this.texScale = [
      Math.min(1, canvasAspect / videoAspect),
      Math.min(1, videoAspect / canvasAspect),
    ];

    gl.bindTexture(gl.TEXTURE_2D, this.tex);
    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, video);

    const { prog, locs } = this.program(filterId, filterBody);
    gl.useProgram(prog);
    gl.uniform1i(locs.uTex, 0);
    gl.uniform2f(locs.uRes, canvas.width, canvas.height);
    gl.uniform2f(locs.uTexScale, this.texScale[0], this.texScale[1]);
    gl.uniform1f(locs.uTime, opts.time);
    gl.uniform1f(locs.uMirror, opts.mirror ? 1 : 0);
    gl.uniform2f(locs.uFace, opts.face.x, opts.face.y);
    gl.uniform1f(locs.uFaceR, opts.face.r);
    gl.uniform1f(locs.uFaceOn, opts.face.on);
    gl.uniform2f(locs.uMouth, opts.face.mouthX, opts.face.mouthY);
    gl.uniform1f(locs.uMouthOpen, opts.face.mouthOpen);
    gl.uniform4f(locs.uEyes, ...opts.face.eyes);
    gl.uniform1f(locs.uTestCard, opts.testCard ? 1 : 0);
    gl.uniform1i(locs.uMask, 1);
    gl.uniform1f(locs.uHasMask, this.hasMask ? 1 : 0);
    gl.uniform2f(locs.uSlosh, opts.slosh?.[0] ?? 0, opts.slosh?.[1] ?? 0);

    gl.bindVertexArray(this.vao);
    gl.disable(gl.DEPTH_TEST);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    gl.bindVertexArray(null);
  }
}
