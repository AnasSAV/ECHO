// In development the Vite dev server proxies /api to the backend (see vite.config.ts),
// so the browser only needs to reach the frontend's port. This keeps the app working
// over SSH/VS Code port forwarding and makes API requests same-origin.
// Set VITE_API_BASE_URL to call a backend directly (e.g. for production builds).
export const API_BASE: string =
  import.meta.env.VITE_API_BASE_URL || (import.meta.env.DEV ? '/api' : 'http://localhost:8000');
