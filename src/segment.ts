import { ImageSegmenter, FilesetResolver } from "@mediapipe/tasks-vision";

// Person segmentation: keeps an offscreen canvas whose alpha channel is the
// person-confidence mask for the current video frame. The overlay uses it to
// erase fish where the person is, so they appear to swim behind the head.

export class PersonMask {
  ready = false;
  hasMask = false;
  version = 0; // bumps whenever maskCanvas changes, so the GPU upload can skip
  maskCanvas = document.createElement("canvas");
  private ctx = this.maskCanvas.getContext("2d")!;
  private seg: ImageSegmenter | null = null;
  private loading: Promise<void> | null = null;
  private lastTs = -1;
  private imageData: ImageData | null = null;

  load(): Promise<void> {
    if (!this.loading) {
      this.loading = this.init().catch((err) => {
        this.loading = null;
        throw err;
      });
    }
    return this.loading;
  }

  private async init() {
    const base = import.meta.env.BASE_URL;
    const fileset = await FilesetResolver.forVisionTasks(`${base}mediapipe/wasm`);
    const options = {
      baseOptions: {
        modelAssetPath: `${base}mediapipe/selfie_segmenter.tflite`,
        delegate: "GPU" as const,
      },
      runningMode: "VIDEO" as const,
      outputConfidenceMasks: true,
      outputCategoryMask: false,
    };
    try {
      this.seg = await ImageSegmenter.createFromOptions(fileset, options);
    } catch {
      this.seg = await ImageSegmenter.createFromOptions(fileset, {
        ...options,
        baseOptions: { ...options.baseOptions, delegate: "CPU" as const },
      });
    }
    this.ready = true;
  }

  update(video: HTMLVideoElement) {
    if (!this.seg || video.readyState < 2 || video.videoWidth === 0) return;
    const ts = performance.now();
    // ~15Hz: the mask is soft-edged and only drives occlusion, so running it
    // faster costs inference time without changing what you see.
    if (ts - this.lastTs < 66) return;
    this.lastTs = ts;

    const result = this.seg.segmentForVideo(video, ts);
    const masks = result.confidenceMasks;
    if (!masks || masks.length === 0) return;
    // Single-mask output = person confidence; two-mask output = [background, person].
    const m = masks.length >= 2 ? masks[1] : masks[0];
    const w = m.width;
    const h = m.height;
    const conf = m.getAsFloat32Array();

    if (this.maskCanvas.width !== w || this.maskCanvas.height !== h) {
      this.maskCanvas.width = w;
      this.maskCanvas.height = h;
      this.imageData = null;
    }
    if (!this.imageData) this.imageData = this.ctx.createImageData(w, h);
    const px = this.imageData.data;
    for (let i = 0; i < conf.length; i++) {
      px[i * 4 + 3] = conf[i] * 255; // alpha only — rgb stays 0
    }
    this.ctx.putImageData(this.imageData, 0, 0);
    this.hasMask = true;
    this.version++;
    masks.forEach((mm) => mm.close());
  }
}
