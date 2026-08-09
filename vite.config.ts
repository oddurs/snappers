import { defineConfig } from "vite";

export default defineConfig({
  // Relative base so the build works from any path — GitHub Pages serves this
  // from /<repo>/, not the domain root. Runtime asset paths must go through
  // import.meta.env.BASE_URL for the same reason.
  base: "./",
});
