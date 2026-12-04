/**
 * Vite configuration: the dev server (port, /api proxy) and the build.
 *
 * The browser only talks to this server. Requests to /api are forwarded to
 * the FastAPI backend, so the page and the API share one origin: no CORS
 * setup is needed, and the login token never leaves 127.0.0.1.
 */
import path from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// The backend address (backend/app/config.py: api_host + api_port).
// Another backend: FOLIO_API_URL=http://127.0.0.1:9000 npm run dev
const apiUrl = process.env.FOLIO_API_URL ?? "http://127.0.0.1:8100";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  resolve: {
    alias: { "@": path.resolve(import.meta.dirname, "src") }, // import "@/lib/api" = src/lib/api
  },
  server: {
    host: "127.0.0.1",
    port: 5173, // 80, 8000 and 8080 are taken on the dev machine
    strictPort: true, // fail if the port is busy instead of silently moving to another one
    proxy: { "/api": apiUrl },
  },
});
