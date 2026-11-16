import { defineConfig } from 'vite'

// `npm run dev` serves the page with hot reload and forwards /api to the Go
// demo server (quanta-demo, port 8090), so the live race and the simulator work
// while the page is being edited. `npm run build` writes web/dist, which
// quanta-demo serves. A relative base lets the same build sit under a
// sub-path, such as GitHub Pages.
export default defineConfig({
  base: './',
  server: { proxy: { '/api': 'http://127.0.0.1:8090' } },
  build: { outDir: 'dist' },
})
