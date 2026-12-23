import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Tauri expects a fixed dev port + relative asset base so the bundled webview can load the build.
export default defineConfig({
  plugins: [react()],
  base: "./",
  clearScreen: false,
  server: { port: 1420, strictPort: true },
  // Never inline assets as data: URLs: the desktop content security policy only loads fonts and
  // images served from the app itself.
  build: { outDir: "dist", target: "es2022", sourcemap: false, assetsInlineLimit: 0 },
});
