import {defineConfig} from 'vite'
import {fileURLToPath} from 'node:url'

// Load just the icons used by the desktop instead of walking the full catalog.
export default defineConfig({
  resolve: {alias: [{ find: /^lucide-react$/, replacement: fileURLToPath(new URL('./src/icons.js',import.meta.url)) }]}
})
