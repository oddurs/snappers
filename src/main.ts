import "./style.css";
import { GLRenderer } from "./gl";
import { FILTERS, type Filter } from "./filters";
import { FaceTracker } from "./face";
import { Recorder } from "./record";
import { PersonMask } from "./segment";
import { Scene3D } from "./scene3d";
import { PostFX } from "./postfx";

const $ = <T extends HTMLElement>(sel: string) => document.querySelector(sel) as T;

const glCanvas = $<HTMLCanvasElement>("#gl");
const startEl = $<HTMLDivElement>("#start");
const brandEl = $<HTMLElement>("#brand");
const hudEl = $<HTMLDivElement>("#hud");
const chipsEl = $<HTMLDivElement>("#chips");
const toastEl = $<HTMLDivElement>("#toast");
const statsEl = $<HTMLPreElement>("#stats");
const flashEl = $<HTMLDivElement>("#flash");

const video = document.createElement("video");
video.playsInline = true;
video.muted = true;

let renderer: GLRenderer;
let scene: Scene3D;
let post: PostFX;
const tracker = new FaceTracker();
const person = new PersonMask();

let stream: MediaStream | null = null;
let facing: "user" | "environment" = "user";
let filterIndex = 0;
let filter: Filter = FILTERS[0];
let lastT = 0;
let toastTimer = 0;
let started = false;
let dprCap = 2;
let lastDpr = 1;
// Viewport size is cached and settled rather than read per frame: a phone's
// URL bar sliding in and out would otherwise reallocate every render target
// several times a second.
let viewW = window.innerWidth;
let viewH = window.innerHeight;
let resizeTimer = 0;
const chipButtons: HTMLButtonElement[] = [];

// Smoothed face state in canvas uv (y-up). Starts centered-ish so the dome
// has somewhere sensible to fade in.
const face = {
  x: 0.5,
  y: 0.6,
  r: 0.13,
  on: 0,
  mouthX: 0.5,
  mouthY: 0.52,
  mouthOpen: 0,
  eyes: [0.46, 0.66, 0.54, 0.66] as [number, number, number, number],
};

// Water in the bowl, as a spring-damper driven by how fast your head moves.
// It lags into a turn and rocks back once you stop, which is most of why the
// bowl reads as a container of liquid rather than a lens.
const slosh = { x: 0, y: 0, vx: 0, vy: 0, px: 0.5, py: 0.6 };

function updateSlosh(dt: number) {
  const dx = (face.x - slosh.px) / Math.max(dt, 1e-3);
  const dy = (face.y - slosh.py) / Math.max(dt, 1e-3);
  slosh.px = face.x;
  slosh.py = face.y;
  // Head velocity kicks the surface; the spring (~0.8Hz) pulls it level again.
  // The drive gain is what decides how lively the water is: a gentle turn just
  // rocks it, a proper bob throws it over the lip.
  slosh.vx += (dx * 7.0 - slosh.x * 26) * dt;
  slosh.vy += (dy * 4.0 - slosh.y * 30) * dt;
  slosh.vx *= Math.exp(-dt * 3.4);
  slosh.vy *= Math.exp(-dt * 4.0);
  slosh.x = Math.max(-0.35, Math.min(0.35, slosh.x + slosh.vx * dt));
  slosh.y = Math.max(-0.2, Math.min(0.2, slosh.y + slosh.vy * dt));
  // enough tilt and the water goes over the lip
  lastSpill = Math.max(0, Math.abs(slosh.x) * 3.4 - 0.2);
}

let lastSpill = 0;

const NO_FACE = {
  x: 0.5, y: 0.5, r: 0, on: 0,
  mouthX: 0.5, mouthY: 0.5, mouthOpen: 0,
  eyes: [0.5, 0.5, 0.5, 0.5] as [number, number, number, number],
};

// Dev aid: ?fakeface pins a synthetic face so face filters can be previewed
// without a real face in frame (e.g. headless tests, desk debugging).
const params = new URLSearchParams(location.search);
const fakeFace = params.has("fakeface");
// ?stats shows a live frame-time/resolution readout — the only way to see how
// this actually performs on a given phone.
const showStats = params.has("stats");
// ?testcard swaps the camera for a calibration grid, so lens/refraction
// geometry is readable without a real face in frame.
const testCard = params.has("testcard");

function toast(msg: string, ms = 2600) {
  toastEl.textContent = msg;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (toastEl.hidden = true), ms);
}

// ---------- camera ----------

async function openCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      facingMode: facing,
      width: { ideal: 1280 },
      height: { ideal: 720 },
      // 60fps capture would double texture-upload cost for no visible gain
      frameRate: { ideal: 30, max: 30 },
    },
  });
  video.srcObject = stream;
  await video.play();
}

function closeCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.srcObject = null;
}

// ---------- filter chips ----------

function buildChips() {
  FILTERS.forEach((f, i) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.role = "tab";
    b.setAttribute("aria-selected", String(i === filterIndex));
    b.innerHTML = `<span class="em">${f.emoji}</span>${f.name}`;
    b.addEventListener("click", () => selectFilter(i));
    chipButtons.push(b);
    chipsEl.appendChild(b);
  });
}

function selectFilter(i: number, announce = false) {
  filterIndex = ((i % FILTERS.length) + FILTERS.length) % FILTERS.length;
  const f = FILTERS[filterIndex];
  filter = f;
  chipButtons.forEach((c, j) => c.setAttribute("aria-selected", String(j === filterIndex)));
  chipButtons[filterIndex].scrollIntoView({
    behavior: "smooth",
    inline: "center",
    block: "nearest",
  });
  if (announce) toast(`${f.emoji} ${f.name}`, 900);

  if (f.face && !tracker.ready && !fakeFace) {
    toast("loading fish magic… 🐟");
    tracker.load().then(
      () => toast("fish ready 🐠", 1500),
      () => toast("face tracking failed on this device")
    );
  }
  // segmentation drives occlusion and the ghost; load it quietly, shrug if it fails
  if (f.mask && !person.ready && !fakeFace) {
    person.load().catch(() => {});
  }
}

// ---------- face coordinate plumbing ----------
// Detector gives video-frame uv (top-left origin). The shader works in canvas
// uv (bottom-left origin) after cover-crop + mirroring, so convert through the
// same transform the video sampler uses.

function vidToCanvas(px: number, py: number): [number, number] {
  const [sx, sy] = renderer.texScale;
  let cx = (px - 0.5) / sx + 0.5;
  const cy = (0.5 - py) / sy + 0.5; // flip to y-up (texture is y-flipped at upload)
  if (facing === "user") cx = 1 - cx;
  return [cx, cy];
}

function updateFace(dt: number) {
  tracker.update(video);
  const raw = tracker.face;
  const k = 1 - Math.exp(-dt * 10);
  const kFast = 1 - Math.exp(-dt * 16); // mouth-open reacts snappier
  const kOn = 1 - Math.exp(-dt * 6);

  if (raw) {
    const [cx, cy] = vidToCanvas(raw.x, raw.y);
    const [mx, my] = vidToCanvas(raw.mouth.x, raw.mouth.y);
    const [e0x, e0y] = vidToCanvas(raw.eyes[0].x, raw.eyes[0].y);
    const [e1x, e1y] = vidToCanvas(raw.eyes[1].x, raw.eyes[1].y);
    const cr = raw.r / renderer.texScale[1];

    face.x += (cx - face.x) * k;
    face.y += (cy - face.y) * k;
    face.r += (cr - face.r) * k;
    face.mouthX += (mx - face.mouthX) * k;
    face.mouthY += (my - face.mouthY) * k;
    face.mouthOpen += (raw.mouthOpen - face.mouthOpen) * kFast;
    const target = [e0x, e0y, e1x, e1y];
    face.eyes = face.eyes.map((v, i) => v + (target[i] - v) * k) as typeof face.eyes;
    face.on += (1 - face.on) * kOn;
  } else {
    face.on += (0 - face.on) * kOn * 0.5; // fade out slowly on dropouts
  }
}

// ---------- render loop ----------

function frame(t: number) {
  if (!running) return;
  rafId = requestAnimationFrame(frame);
  const dt = Math.min(0.05, (t - lastT) / 1000 || 0.016);
  lastT = t;

  const dpr = Math.min(dprCap, window.devicePixelRatio || 1);
  lastDpr = dpr;
  const w = viewW;
  const h = viewH;
  renderer.resize(w, h, dpr);

  if (filter.face) {
    if (fakeFace) {
      // sway and bob, so slosh-driven effects can be seen without a real head
      face.x = 0.5 + Math.sin(t / 380) * 0.12;
      face.y = 0.62 + Math.sin(t / 700) * 0.035;
      face.r = 0.13;
      face.on = 1;
      face.mouthX = face.x;
      face.mouthY = face.y - 0.08;
      face.mouthOpen = Math.max(0, Math.sin(t / 500)); // cycles open/closed
      face.eyes = [0.45, 0.67, 0.55, 0.67];
    } else if (tracker.ready) {
      updateFace(dt);
    }
    updateSlosh(dt);
  }

  if (filter.mask && person.ready && !fakeFace) person.update(video);
  renderer.uploadMask(
    filter.mask && person.hasMask ? person.maskCanvas : null,
    person.version
  );

  const posted = post.begin(glCanvas.width, glCanvas.height);

  renderer.draw(video, filter.id, filter.body, {
    time: t / 1000,
    mirror: facing === "user",
    face: filter.face ? face : NO_FACE,
    testCard,
    slosh: [slosh.x, slosh.y],
  });

  if (filter.scene && face.on > 0.01) {
    scene.draw({
      mode: filter.scene,
      headX: face.x,
      headY: face.y,
      // the scene's unit radius matches whatever the filter's shader uses
      headR: face.r * (filter.headScale ?? 1),
      alpha: face.on,
      mouthX: face.mouthX,
      mouthY: face.mouthY,
      mouthOpen: face.mouthOpen,
      dt,
      time: t / 1000,
      sloshX: slosh.x,
      spill: lastSpill,
      maskTex: renderer.hasMask ? renderer.maskTex : null,
      texScale: renderer.texScale,
      mirror: facing === "user",
    });
    if (filter.scene === "fish") {
      // resolve what's drawn so far so the bubbles can refract it
      const behind = posted ? post.snapshot() : null;
      if (behind) scene.drawBubbles(behind);
    }
  }

  if (posted) post.end(t / 1000);
  trackPerformance(dt);
  updateStats(t);
}

// ---------- render loop lifecycle ----------
// Nothing should render while the app is backgrounded or while a capture is
// being reviewed — that's pure battery burn behind an opaque screen.

let running = false;
let rafId = 0;

function startLoop() {
  if (running) return;
  running = true;
  lastT = performance.now();
  rafId = requestAnimationFrame(frame);
}

function stopLoop() {
  running = false;
  cancelAnimationFrame(rafId);
}

// ---------- adaptive quality ----------
// MSAA and the bloom chain are real work on a phone, so phones start partway
// up the ladder and climb only if the frames are actually cheap. A downgrade
// lowers the ceiling permanently, which is what stops it oscillating.

const TIERS = [
  { dpr: 1.0, samples: 0, bloom: 1 },
  { dpr: 1.5, samples: 0, bloom: 1 },
  { dpr: 1.75, samples: 2, bloom: 2 },
  { dpr: 2.0, samples: 4, bloom: 2 },
];

const isMobile =
  matchMedia("(pointer: coarse)").matches || /iPhone|iPad|Android/.test(navigator.userAgent);

let tier = isMobile ? 1 : TIERS.length - 1;
let tierCeiling = TIERS.length - 1;
let frameEma = 1 / 60;
let slowFrames = 0;
let fastFrames = 0;
let warmup = 0;
// requestAnimationFrame is vsync-locked, so a perfect frame is 16.7ms at 60Hz
// and 8.3ms at 120Hz. Judging "is there headroom" against a fixed millisecond
// budget would be wrong on both; judge against the display's own interval.
let bestDt = 1 / 60;

function applyTier() {
  const q = TIERS[tier];
  dprCap = q.dpr;
  post.setSamples(q.samples);
  post.setBloomIterations(q.bloom);
}

function trackPerformance(dt: number) {
  frameEma += (dt - frameEma) * 0.05;
  if (warmup < 60) {
    warmup++;
    return; // startup frames are noisy: model loads, shader compiles, layout
  }
  bestDt = Math.min(Math.max(dt, 1 / 125), bestDt);

  // vsync-bound means the GPU finished early and waited: that's headroom.
  if (frameEma > Math.max(bestDt * 1.5, 0.022)) {
    slowFrames++;
    fastFrames = 0;
  } else if (frameEma < bestDt * 1.12) {
    fastFrames++;
    slowFrames = 0;
  } else {
    slowFrames = fastFrames = 0;
  }

  if (slowFrames > 60 && tier > 0) {
    tier--;
    tierCeiling = tier; // never climb back to a tier that proved too slow
    slowFrames = 0;
    applyTier();
  } else if (fastFrames > 240 && tier < tierCeiling) {
    tier++;
    fastFrames = 0;
    applyTier();
  }
}

// ---------- stats overlay (?stats) ----------

let statsAt = 0;

function updateStats(t: number) {
  if (!showStats || t - statsAt < 250) return;
  statsAt = t;
  const { hdr, samples } = post.info();
  statsEl.textContent = [
    `${(1 / frameEma).toFixed(0)} fps · ${(frameEma * 1000).toFixed(1)} ms`,
    `${glCanvas.width}×${glCanvas.height} @${lastDpr.toFixed(2)}x (cap ${dprCap})`,
    `tier ${tier}/${tierCeiling} · msaa ${samples || "off"} · ${hdr ? "hdr" : "ldr"}`,
    `face ${tracker.ready ? "on" : "–"} · seg ${person.ready ? "on" : "–"}`,
    `slosh ${slosh.x.toFixed(3)} spill ${lastSpill.toFixed(2)} drops ${scene.debug().drops}`,
  ].join("\n");
}

// ---------- capture: tap = photo, hold = video ----------

const recorder = new Recorder();
const shutterEl = $<HTMLButtonElement>("#shutter");
const rectimeEl = $<HTMLSpanElement>("#rectime");
let pressTimer = 0;
let recTicker = 0;
let recStart = 0;
let suppressClick = false;

async function saveBlob(blob: Blob, name: string) {
  const file = new File([blob], name, { type: blob.type });
  if (navigator.canShare?.({ files: [file] })) {
    try {
      await navigator.share({ files: [file] });
      return;
    } catch {
      // user cancelled the share sheet — fall through to download
    }
  }
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

// ---------- capture preview ----------

const previewEl = $<HTMLDivElement>("#preview");
const pimgEl = $<HTMLImageElement>("#pimg");
const pvidEl = $<HTMLVideoElement>("#pvid");
let pending: { blob: Blob; name: string; url: string } | null = null;

function showPreview(blob: Blob, name: string) {
  toastEl.hidden = true; // nothing should float over the review screen
  stopLoop(); // the live feed is hidden behind the modal — stop drawing it
  const url = URL.createObjectURL(blob);
  pending = { blob, name, url };
  const isVideo = blob.type.startsWith("video");
  pimgEl.hidden = isVideo;
  pvidEl.hidden = !isVideo;
  if (isVideo) pvidEl.src = url;
  else pimgEl.src = url;
  previewEl.hidden = false;
}

async function closePreview() {
  previewEl.hidden = true;
  if (started && !document.hidden) {
    // the app may have been backgrounded while reviewing, which released the
    // camera — reopen it before resuming, or the feed comes back black
    if (!stream) {
      try {
        await openCamera();
      } catch {
        toast("camera unavailable — reload to retry", 4000);
        return;
      }
    }
    startLoop();
  }
  pvidEl.pause();
  pvidEl.removeAttribute("src");
  pimgEl.removeAttribute("src");
  if (pending) URL.revokeObjectURL(pending.url);
  pending = null;
}

async function capture() {
  flashEl.classList.remove("pop");
  void flashEl.offsetWidth; // restart animation
  flashEl.classList.add("pop");

  const blob = await new Promise<Blob | null>((res) => glCanvas.toBlob(res, "image/png"));
  if (blob) showPreview(blob, "snappers.png");
}

function startRec() {
  if (recorder.active) return;
  if (!recorder.start(glCanvas)) {
    toast("video recording not supported here");
    return;
  }
  shutterEl.classList.add("rec");
  rectimeEl.hidden = false;
  recStart = performance.now();
  recTicker = window.setInterval(() => {
    const s = Math.floor((performance.now() - recStart) / 1000);
    rectimeEl.textContent = `● 0:${String(s).padStart(2, "0")}`;
    if (s >= 60) stopRec(); // keep clips shareable
  }, 250);
}

async function stopRec() {
  if (!recorder.active) return;
  clearInterval(recTicker);
  shutterEl.classList.remove("rec");
  rectimeEl.hidden = true;
  const blob = await recorder.stop();
  const dur = (performance.now() - recStart) / 1000;
  if (!blob || dur < 0.5) return; // accidental hold — ignore
  const ext = blob.type.includes("mp4") ? "mp4" : "webm";
  showPreview(blob, `snappers.${ext}`);
}

// ---------- boot ----------

async function start() {
  try {
    if (!renderer) {
      renderer = new GLRenderer(glCanvas);
      scene = new Scene3D(renderer.gl);
      post = new PostFX(renderer.gl);
    }
  } catch {
    toast("this browser can't do WebGL2 😢", 6000);
    return;
  }
  try {
    await openCamera();
  } catch {
    toast("camera permission needed — check browser settings", 5000);
    return;
  }
  startEl.classList.add("hiding");
  brandEl.hidden = false;
  hudEl.hidden = false;
  statsEl.hidden = !showStats;
  started = true;
  viewW = window.innerWidth;
  viewH = window.innerHeight;
  applyTier();
  startLoop();

  if (!localStorage.getItem("snappers-hints")) {
    localStorage.setItem("snappers-hints", "1");
    setTimeout(() => toast("swipe for filters · hold shutter for video", 3500), 900);
  }

  // Most filters here need the face model, so fetch it during the idle moment
  // after the camera opens rather than making the first tap wait on it.
  // Skipped when the user has asked the browser to conserve data.
  const conn = (navigator as unknown as { connection?: { saveData?: boolean } }).connection;
  if (!conn?.saveData && !fakeFace) {
    const idle =
      (window as unknown as { requestIdleCallback?: (cb: () => void) => void })
        .requestIdleCallback ?? ((cb: () => void) => setTimeout(cb, 2000));
    idle(() => tracker.load().catch(() => {}));
  }
}

buildChips();
$("#open").addEventListener("click", start);

// Backgrounding the app releases the camera (and its indicator light) instead
// of leaving it streaming into a loop nobody is watching.
document.addEventListener("visibilitychange", async () => {
  if (document.hidden) {
    if (recorder.active) await stopRec();
    stopLoop();
    closeCamera();
  } else if (started && previewEl.hidden) {
    try {
      await openCamera();
      startLoop();
    } catch {
      toast("camera unavailable — reload to retry", 4000);
    }
  }
});

const onResize = () => {
  clearTimeout(resizeTimer);
  resizeTimer = window.setTimeout(() => {
    viewW = window.innerWidth;
    viewH = window.innerHeight;
  }, 220);
};
window.addEventListener("resize", onResize);
window.visualViewport?.addEventListener("resize", onResize);

// tap = photo, press-and-hold = video
shutterEl.addEventListener("pointerdown", () => {
  pressTimer = window.setTimeout(startRec, 300);
});
window.addEventListener("pointerup", () => {
  clearTimeout(pressTimer);
  if (recorder.active) {
    suppressClick = true;
    stopRec();
  }
});
shutterEl.addEventListener("click", () => {
  if (suppressClick) {
    suppressClick = false;
    return;
  }
  capture();
});
shutterEl.addEventListener("contextmenu", (e) => e.preventDefault());

$("#psave").addEventListener("click", async () => {
  if (!pending) return;
  const { blob, name } = pending;
  void closePreview();
  await saveBlob(blob, name);
  toast("saved ✓", 1400);
});
$("#pdiscard").addEventListener("click", () => void closePreview());

// swipe anywhere on the feed (or arrow keys) to change filters
let swipeFrom: { x: number; y: number } | null = null;
glCanvas.addEventListener("pointerdown", (e) => {
  swipeFrom = { x: e.clientX, y: e.clientY };
});
glCanvas.addEventListener("pointerup", (e) => {
  if (!swipeFrom) return;
  const dx = e.clientX - swipeFrom.x;
  const dy = e.clientY - swipeFrom.y;
  swipeFrom = null;
  if (Math.abs(dx) > 48 && Math.abs(dx) > Math.abs(dy) * 1.4) {
    selectFilter(filterIndex + (dx < 0 ? 1 : -1), true);
  }
});
window.addEventListener("keydown", (e) => {
  if (e.key === "ArrowRight") selectFilter(filterIndex + 1, true);
  if (e.key === "ArrowLeft") selectFilter(filterIndex - 1, true);
});

$("#flip").addEventListener("click", async () => {
  facing = facing === "user" ? "environment" : "user";
  try {
    await openCamera();
  } catch {
    facing = facing === "user" ? "environment" : "user";
    toast("couldn't switch camera");
  }
});
