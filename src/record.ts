// Video capture: composites the WebGL feed + fish overlay into one canvas and
// records it with MediaRecorder (mp4 on Safari, webm on Chrome).

export class Recorder {
  private mr: MediaRecorder | null = null;
  private chunks: Blob[] = [];
  private onStopped: ((blob: Blob | null) => void) | null = null;

  get active() {
    return this.mr !== null;
  }

  start(canvas: HTMLCanvasElement): boolean {
    if (this.mr) return false;
    if (typeof MediaRecorder === "undefined") return false;

    let mr: MediaRecorder;
    try {
      const stream = canvas.captureStream(30);
      const mime = ["video/mp4", "video/webm;codecs=vp9", "video/webm"].find((t) =>
        MediaRecorder.isTypeSupported(t)
      );
      mr = new MediaRecorder(
        stream,
        mime ? { mimeType: mime, videoBitsPerSecond: 8_000_000 } : undefined
      );
    } catch {
      return false;
    }

    this.chunks = [];
    mr.ondataavailable = (e) => {
      if (e.data.size > 0) this.chunks.push(e.data);
    };
    mr.onstop = () => {
      const blob = new Blob(this.chunks, { type: mr.mimeType || "video/webm" });
      this.mr = null;
      this.onStopped?.(blob.size > 0 ? blob : null);
      this.onStopped = null;
    };
    mr.start(250);
    this.mr = mr;
    return true;
  }

  stop(): Promise<Blob | null> {
    return new Promise((resolve) => {
      if (!this.mr) return resolve(null);
      this.onStopped = resolve;
      this.mr.stop();
    });
  }
}
