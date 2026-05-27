import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), "");
  const proxyTarget = env.VITE_PROXY_TARGET || "http://127.0.0.1:8765";
  const usePolling = env.CHOKIDAR_USEPOLLING === "true";

  return {
    plugins: [react()],
    server: {
      host: true,
      port: 5173,
      strictPort: true,
      watch: usePolling ? { usePolling: true, interval: 100 } : undefined,
      proxy: {
        "/health": proxyTarget,
        "/readiness": proxyTarget,
        "/models": proxyTarget,
        "/registry": proxyTarget,
        "/api": { target: proxyTarget, ws: true },
        "/mock": { target: proxyTarget, ws: true },
      },
    },
  };
});
