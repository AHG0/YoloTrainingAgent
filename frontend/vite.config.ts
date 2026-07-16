import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig(({ mode }) => {
  const rootEnv = loadEnv(mode, "..", "");
  const backendTarget = rootEnv.VITE_BACKEND_TARGET
    ?? `http://${rootEnv.API_HOST || "127.0.0.1"}:${rootEnv.API_PORT || "7000"}`;
  return {
    plugins: [react()],
    server: {
      port: 5173,
      strictPort: true,
      proxy: {
        "/api": backendTarget,
        "/uploads": backendTarget,
        "/data": backendTarget,
      },
    },
  };
});
