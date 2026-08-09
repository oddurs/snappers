// Offscreen render target + post chain.
//
// Everything draws into an HDR (RGBA16F) multisampled buffer, which is then
// resolved, bright-passed, blurred and composited back to the canvas. Rendering
// in HDR is what makes the bloom selective: only genuinely superwhite pixels
// (speculars, caustics, bubble glints) glow, instead of every bright shirt.
// Each capability degrades on its own — HDR, then MSAA — so weak GPUs still run.

const QUAD_VS = `#version 300 es
layout(location = 0) in vec2 aPos;
out vec2 vUv;
void main() {
  vUv = aPos * 0.5 + 0.5;
  gl_Position = vec4(aPos, 0.0, 1.0);
}`;

const BRIGHT_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uTex;
uniform float uThreshold;
void main() {
  vec3 c = texture(uTex, vUv).rgb;
  float l = max(max(c.r, c.g), c.b);
  float k = max(0.0, l - uThreshold) / max(l, 1e-4);
  outColor = vec4(c * k, 1.0);
}`;

// separable 9-tap gaussian, 5 samples via linear filtering
const BLUR_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uTex;
uniform vec2 uDir; // texel-sized step along one axis
void main() {
  vec3 c = texture(uTex, vUv).rgb * 0.2270270270;
  c += texture(uTex, vUv + uDir * 1.3846153846).rgb * 0.3162162162;
  c += texture(uTex, vUv - uDir * 1.3846153846).rgb * 0.3162162162;
  c += texture(uTex, vUv + uDir * 3.2307692308).rgb * 0.0702702703;
  c += texture(uTex, vUv - uDir * 3.2307692308).rgb * 0.0702702703;
  outColor = vec4(c, 1.0);
}`;

const COMPOSITE_FS = `#version 300 es
precision highp float;
in vec2 vUv;
out vec4 outColor;
uniform sampler2D uScene;
uniform sampler2D uBloom;
uniform float uBloomStrength;
uniform float uAspect;
uniform float uTime;

void main() {
  vec3 c = texture(uScene, vUv).rgb + texture(uBloom, vUv).rgb * uBloomStrength;

  // gentle lens vignette
  float r = length((vUv - 0.5) * vec2(uAspect, 1.0));
  c *= mix(1.0, 0.72, smoothstep(0.45, 1.15, r));

  // a little grain keeps gradients from banding on phone screens
  float n = fract(sin(dot(vUv * uTime, vec2(12.9898, 78.233))) * 43758.5453);
  c += (n - 0.5) * 0.014;

  outColor = vec4(c, 1.0);
}`;

interface Target {
  fbo: WebGLFramebuffer;
  tex: WebGLTexture;
}

export class PostFX {
  private gl: WebGL2RenderingContext;
  private w = 0;
  private h = 0;
  private hdr: boolean;
  private samples = 0;
  private maxSamples = 0;
  private bloomIterations = 2;

  private msFbo: WebGLFramebuffer | null = null;
  private msColor: WebGLRenderbuffer | null = null;
  private msDepth: WebGLRenderbuffer | null = null;
  private depth: WebGLRenderbuffer | null = null;
  private scene: Target | null = null;
  private bloomA: Target | null = null;
  private bloomB: Target | null = null;

  private vao: WebGLVertexArrayObject;
  private bright: WebGLProgram;
  private blur: WebGLProgram;
  private composite: WebGLProgram;
  private u: Record<string, WebGLUniformLocation | null> = {};

  constructor(gl: WebGL2RenderingContext) {
    this.gl = gl;
    this.hdr = !!(
      gl.getExtension("EXT_color_buffer_half_float") ||
      gl.getExtension("EXT_color_buffer_float")
    );
    this.maxSamples = Math.min(4, gl.getParameter(gl.MAX_SAMPLES) as number);
    this.samples = this.maxSamples;

    this.vao = gl.createVertexArray()!;
    gl.bindVertexArray(this.vao);
    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);

    this.bright = this.link(BRIGHT_FS);
    this.blur = this.link(BLUR_FS);
    this.composite = this.link(COMPOSITE_FS);
    this.u.threshold = gl.getUniformLocation(this.bright, "uThreshold");
    this.u.brightTex = gl.getUniformLocation(this.bright, "uTex");
    this.u.blurTex = gl.getUniformLocation(this.blur, "uTex");
    this.u.dir = gl.getUniformLocation(this.blur, "uDir");
    this.u.scene = gl.getUniformLocation(this.composite, "uScene");
    this.u.bloom = gl.getUniformLocation(this.composite, "uBloom");
    this.u.strength = gl.getUniformLocation(this.composite, "uBloomStrength");
    this.u.aspect = gl.getUniformLocation(this.composite, "uAspect");
    this.u.time = gl.getUniformLocation(this.composite, "uTime");
  }

  private link(fs: string): WebGLProgram {
    const gl = this.gl;
    const mk = (type: number, src: string) => {
      const sh = gl.createShader(type)!;
      gl.shaderSource(sh, src);
      gl.compileShader(sh);
      if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
        throw new Error(`post shader: ${gl.getShaderInfoLog(sh)}`);
      }
      return sh;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, mk(gl.VERTEX_SHADER, QUAD_VS));
    gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      throw new Error(`post program: ${gl.getProgramInfoLog(p)}`);
    }
    return p;
  }

  private makeTarget(w: number, h: number, hdr: boolean): Target | null {
    const gl = this.gl;
    const tex = gl.createTexture()!;
    gl.bindTexture(gl.TEXTURE_2D, tex);
    gl.texImage2D(
      gl.TEXTURE_2D, 0,
      hdr ? gl.RGBA16F : gl.RGBA8,
      w, h, 0, gl.RGBA,
      hdr ? gl.HALF_FLOAT : gl.UNSIGNED_BYTE,
      null
    );
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    const fbo = gl.createFramebuffer()!;
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
    const ok = gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE;
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (!ok) {
      gl.deleteTexture(tex);
      gl.deleteFramebuffer(fbo);
      return null;
    }
    return { fbo, tex };
  }

  private release() {
    const gl = this.gl;
    for (const t of [this.scene, this.bloomA, this.bloomB]) {
      if (t) {
        gl.deleteTexture(t.tex);
        gl.deleteFramebuffer(t.fbo);
      }
    }
    this.scene = this.bloomA = this.bloomB = null;
    if (this.msFbo) gl.deleteFramebuffer(this.msFbo);
    if (this.msColor) gl.deleteRenderbuffer(this.msColor);
    if (this.msDepth) gl.deleteRenderbuffer(this.msDepth);
    if (this.depth) gl.deleteRenderbuffer(this.depth);
    this.msFbo = this.msColor = this.msDepth = this.depth = null;
  }

  private build(w: number, h: number) {
    const gl = this.gl;
    this.release();
    this.w = w;
    this.h = h;

    this.scene = this.makeTarget(w, h, this.hdr);
    if (!this.scene && this.hdr) {
      this.hdr = false; // HDR unsupported after all — retry at 8 bits
      this.scene = this.makeTarget(w, h, false);
    }
    const bw = Math.max(1, w >> 1);
    const bh = Math.max(1, h >> 1);
    this.bloomA = this.makeTarget(bw, bh, this.hdr);
    this.bloomB = this.makeTarget(bw, bh, this.hdr);

    const format = this.hdr ? gl.RGBA16F : gl.RGBA8;
    if (this.samples > 1) {
      const fbo = gl.createFramebuffer()!;
      const color = gl.createRenderbuffer()!;
      const depth = gl.createRenderbuffer()!;
      gl.bindRenderbuffer(gl.RENDERBUFFER, color);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.samples, format, w, h);
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
      gl.renderbufferStorageMultisample(gl.RENDERBUFFER, this.samples, gl.DEPTH_COMPONENT16, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, color);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) === gl.FRAMEBUFFER_COMPLETE) {
        this.msFbo = fbo;
        this.msColor = color;
        this.msDepth = depth;
      } else {
        gl.deleteFramebuffer(fbo);
        gl.deleteRenderbuffer(color);
        gl.deleteRenderbuffer(depth);
        this.samples = 0;
      }
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    }

    if (!this.msFbo && this.scene) {
      // no MSAA: the 3D pass still needs depth on the scene target
      const depth = gl.createRenderbuffer()!;
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.scene.fbo);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
      gl.bindFramebuffer(gl.FRAMEBUFFER, null);
      this.depth = depth;
    }
  }

  /** Bind the offscreen buffer; everything after this draws into it. */
  begin(w: number, h: number): boolean {
    if (w !== this.w || h !== this.h || !this.scene) this.build(w, h);
    if (!this.scene) return false;
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.msFbo ?? this.scene.fbo);
    gl.viewport(0, 0, w, h);
    return true;
  }

  /**
   * Resolve what has been drawn so far into a texture and go back to drawing
   * into the same buffer. Lets a later pass read the scene behind it (bubble
   * refraction) — depth is untouched, so it still depth-tests correctly.
   */
  snapshot(): WebGLTexture | null {
    const gl = this.gl;
    if (!this.scene) return null;
    if (this.msFbo) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.msFbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.scene.fbo);
      gl.blitFramebuffer(0, 0, this.w, this.h, 0, 0, this.w, this.h, gl.COLOR_BUFFER_BIT, gl.LINEAR);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.msFbo);
      return this.scene.tex;
    }
    // Without MSAA the scene target is also the draw target, so it can't be
    // sampled while bound. Copy it into the spare bloom buffer instead.
    if (!this.bloomB) return null;
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.scene.fbo);
    gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.bloomB.fbo);
    const bw = Math.max(1, this.w >> 1);
    const bh = Math.max(1, this.h >> 1);
    gl.blitFramebuffer(0, 0, this.w, this.h, 0, 0, bw, bh, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.scene.fbo);
    return this.bloomB.tex;
  }

  /** MSAA sample count; 0 disables it. Rebuilds targets on the next frame. */
  setSamples(n: number) {
    const want = Math.min(n, this.maxSamples);
    if (want === this.samples) return;
    this.samples = want;
    this.w = 0; // force a rebuild on the next begin()
  }

  /** Blur iterations for the bloom chain — each one is two half-res passes. */
  setBloomIterations(n: number) {
    this.bloomIterations = Math.max(1, n);
  }

  info() {
    return { hdr: this.hdr, samples: this.samples, maxSamples: this.maxSamples };
  }

  private pass(target: Target | null, prog: WebGLProgram, w: number, h: number) {
    const gl = this.gl;
    gl.bindFramebuffer(gl.FRAMEBUFFER, target ? target.fbo : null);
    gl.viewport(0, 0, w, h);
    gl.useProgram(prog);
    gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
  }

  /** Resolve, bloom, and composite to the canvas. */
  end(time: number) {
    const gl = this.gl;
    if (!this.scene || !this.bloomA || !this.bloomB) return;
    const { w, h } = this;
    const bw = Math.max(1, w >> 1);
    const bh = Math.max(1, h >> 1);

    if (this.msFbo) {
      gl.bindFramebuffer(gl.READ_FRAMEBUFFER, this.msFbo);
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.scene.fbo);
      gl.blitFramebuffer(0, 0, w, h, 0, 0, w, h, gl.COLOR_BUFFER_BIT, gl.LINEAR);
    }

    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND);
    gl.bindVertexArray(this.vao);

    // bright pass -> A
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.scene.tex);
    gl.useProgram(this.bright);
    gl.uniform1i(this.u.brightTex, 0);
    // in HDR only superwhites glow; in LDR everything clips at 1 so aim lower
    gl.uniform1f(this.u.threshold, this.hdr ? 1.0 : 0.82);
    this.pass(this.bloomA, this.bright, bw, bh);

    // two separable blur iterations for a wide, soft glow
    gl.useProgram(this.blur);
    gl.uniform1i(this.u.blurTex, 0);
    for (let i = 0; i < this.bloomIterations; i++) {
      gl.bindTexture(gl.TEXTURE_2D, this.bloomA.tex);
      gl.useProgram(this.blur);
      gl.uniform2f(this.u.dir, 1 / bw, 0);
      this.pass(this.bloomB, this.blur, bw, bh);

      gl.bindTexture(gl.TEXTURE_2D, this.bloomB.tex);
      gl.useProgram(this.blur);
      gl.uniform2f(this.u.dir, 0, 1 / bh);
      this.pass(this.bloomA, this.blur, bw, bh);
    }

    // composite to the canvas
    gl.useProgram(this.composite);
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, this.scene.tex);
    gl.activeTexture(gl.TEXTURE1);
    gl.bindTexture(gl.TEXTURE_2D, this.bloomA.tex);
    gl.uniform1i(this.u.scene, 0);
    gl.uniform1i(this.u.bloom, 1);
    gl.uniform1f(this.u.strength, this.hdr ? 0.85 : 0.5);
    gl.uniform1f(this.u.aspect, w / h);
    gl.uniform1f(this.u.time, time);
    this.pass(null, this.composite, w, h);

    gl.bindVertexArray(null);
    gl.activeTexture(gl.TEXTURE0);
  }
}
