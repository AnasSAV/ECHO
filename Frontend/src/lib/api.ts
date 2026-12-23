import type { UploadedFile } from "@/types/api";

// The browser only talks to the server that served the page, and that server forwards
// /api to the backend: the Vite dev server in development (vite.config.ts), nginx in the
// production image (Frontend/nginx.conf). Requests stay same-origin, so cookies work
// without CORS. Set VITE_API_BASE_URL at build time to call a backend elsewhere.
export const API_BASE: string = import.meta.env.VITE_API_BASE_URL || "/api";

/** Message for a failed response: FastAPI's `detail` when there is one, else the status. */
export async function errorMessage(response: Response): Promise<string> {
  try {
    const { detail } = await response.json();
    if (typeof detail === "string" && detail) return detail;
  } catch {
    // Not JSON (e.g. an error page from a proxy)
  }
  return `Request failed (${response.status})`;
}

export async function postJson<T>(path: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    credentials: "include",
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

export async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, { credentials: "include", signal });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}

export async function uploadAudio(file: File, model: string): Promise<UploadedFile> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("model", model);
  const response = await fetch(`${API_BASE}/upload`, {
    method: "POST",
    credentials: "include",
    body: formData,
  });
  if (!response.ok) throw new Error(await errorMessage(response));
  return response.json();
}
