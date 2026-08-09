# snappers 🐠

Silly camera filters that run entirely in your browser. No app, no upload — the
video never leaves your device.

Point a phone at the deployed page, tap **open camera**, and swipe between
filters. Tap the shutter for a photo, hold it to record a clip.

## The filters

Each one is a scene with its own rendering technique rather than a colour tweak.

| | | |
|---|---|---|
| 🐠 | **fishtank** | A glass bowl of water over your head. The dome is a ray-traced sphere refracting through Snell's law with per-channel dispersion; inside there's a rippling waterline, caustics, and 3D fish that swim behind your head using live person segmentation. |
| 👽 | **abducted** | A saucer hovers overhead with a volumetric tractor beam. Debris spirals up the cone, your head stretches toward the ship, and the beam thins over your body so you stay readable inside it. |
| 👻 | **ghost** | Segmentation turned spectral: the world drains cold, your body goes translucent with noise eating into the edges, your silhouette burns, and wisps peel upward off your outline. |
| 🪞 | **chrome** | Material replacement. A surface normal is estimated from image luminance, then the whole world is re-lit as poured liquid metal in a studio environment. |

## How it works

- **Rendering** — WebGL2. Everything draws into an HDR (`RGBA16F`) multisampled
  buffer, then a bright-pass, blur and composite chain adds selective bloom, so
  only genuine highlights glare. HDR and MSAA each degrade independently if the
  GPU can't do them.
- **Tracking** — MediaPipe Face Landmarker (478 points plus expression
  blendshapes) and Selfie Segmenter, both self-hosted and run on-device.
- **Performance** — a quality ladder starts phones partway up and climbs only
  when frames prove cheap, judged against the display's own refresh interval
  rather than a fixed millisecond budget.

## Development

```bash
npm install
npm run dev
```

Debug flags: `?stats` for a live fps/resolution/quality readout, `?fakeface` to
preview face filters with no face in frame, `?testcard` to swap the camera for a
calibration grid (useful for reading lens and refraction geometry).

## Requirements

A browser with WebGL2 and camera access, served over HTTPS (or localhost).
