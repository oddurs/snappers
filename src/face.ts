import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";

// Face in video frame coordinates: uv with top-left origin, y down.
// r = head half-height. mouthOpen is 0..1 (jawOpen blendshape).
export interface RawFace {
  x: number;
  y: number;
  r: number;
  mouth: { x: number; y: number };
  mouthOpen: number;
  eyes: [{ x: number; y: number }, { x: number; y: number }];
}

// Landmark indices (478-point face mesh): 10 = top of forehead, 152 = chin,
// 13/14 = inner lips, 468/473 = iris centers.
const TOP = 10;
const CHIN = 152;
const LIP_UP = 13;
const LIP_DOWN = 14;
const IRIS_A = 468;
const IRIS_B = 473;

export class FaceTracker {
  face: RawFace | null = null;
  ready = false;
  private landmarker: FaceLandmarker | null = null;
  private loading: Promise<void> | null = null;
  private lastTs = -1;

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
        modelAssetPath: `${base}mediapipe/face_landmarker.task`,
        delegate: "GPU" as const,
      },
      runningMode: "VIDEO" as const,
      numFaces: 1,
      outputFaceBlendshapes: true,
    };
    try {
      this.landmarker = await FaceLandmarker.createFromOptions(fileset, options);
    } catch {
      // Some devices/browsers can't do the GPU delegate — fall back to CPU.
      this.landmarker = await FaceLandmarker.createFromOptions(fileset, {
        ...options,
        baseOptions: { ...options.baseOptions, delegate: "CPU" as const },
      });
    }
    this.ready = true;
  }

  update(video: HTMLVideoElement) {
    if (!this.landmarker || video.readyState < 2 || video.videoWidth === 0) return;
    const ts = performance.now();
    if (ts - this.lastTs < 30) return; // ~30Hz is plenty; positions are smoothed
    this.lastTs = ts;

    const result = this.landmarker.detectForVideo(video, ts);
    const lm = result.faceLandmarks[0];
    if (!lm) {
      this.face = null;
      return;
    }

    const top = lm[TOP];
    const chin = lm[CHIN];
    const jawOpen =
      result.faceBlendshapes?.[0]?.categories.find((c) => c.categoryName === "jawOpen")
        ?.score ?? 0;

    this.face = {
      x: (top.x + chin.x) / 2,
      y: (top.y + chin.y) / 2,
      r: (Math.hypot(top.x - chin.x, top.y - chin.y) / 2) * 1.15,
      mouth: {
        x: (lm[LIP_UP].x + lm[LIP_DOWN].x) / 2,
        y: (lm[LIP_UP].y + lm[LIP_DOWN].y) / 2,
      },
      mouthOpen: Math.min(1, jawOpen * 1.4),
      eyes: [
        { x: lm[IRIS_A].x, y: lm[IRIS_A].y },
        { x: lm[IRIS_B].x, y: lm[IRIS_B].y },
      ],
    };
  }
}
