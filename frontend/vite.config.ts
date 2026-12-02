import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// "vite build --mode public" (npm run build:public) replaces the laboratory tools with their inert
// stub, so the released application carries no research interface.
export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss()],
  base: './',
  resolve: mode === 'public'
    ? { alias: [{ find: /^\.\/lab$/, replacement: fileURLToPath(new URL('./src/lab/stub.tsx', import.meta.url)) }] }
    : undefined,
  server: {
    host: '0.0.0.0',
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8765',
    },
  },
}))
