import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const api = "http://localhost:8000";

export default defineConfig({
  plugins: [react()],
  // No inlined files: the server's security policy only allows files from its own address
  build: { assetsDir: "static", assetsInlineLimit: 0 },
  server: { proxy: { "/series": api, "/teams": api, "/images": api } },
  test: { environment: "jsdom", globals: true },
});
