import type { components, paths } from "@/types/schema";

// The browser only talks to the server that served the page, and that server forwards
// /api to the backend: the Vite dev server in development (vite.config.ts), nginx in the
// production image (Frontend/nginx.conf). Requests stay same-origin, so cookies work
// without CORS. Set VITE_API_BASE_URL at build time to call a backend elsewhere.
export const API_BASE: string = import.meta.env.VITE_API_BASE_URL || "/api";

/** Shapes of the API's requests and responses. Generated from the backend: `npm run types`. */
export type Schema = components["schemas"];

type Method = "get" | "post" | "delete";
type PathOf<M extends Method> = { [P in keyof paths]: paths[P][M] extends { responses: unknown } ? P : never }[keyof paths];
type JsonOf<T> = T extends { content: { "application/json": infer Body } } ? Body : never;
type Answer<P extends keyof paths, M extends Method> =
  paths[P][M] extends { responses: infer R } ? JsonOf<R[(200 | 201 | 202) & keyof R]> : never;
type Body<P extends keyof paths> =
  paths[P]["post"] extends { requestBody: infer B } ? JsonOf<B> : undefined;
type Parameter<P extends keyof paths, M extends Method, Place extends "path" | "query"> =
  paths[P][M] extends { parameters: { [K in Place]?: infer T } } ? T : undefined;

interface Options<P extends keyof paths, M extends Method> {
  /** Values for the {placeholders} in the path */
  params?: Parameter<P, M, "path">;
  query?: Parameter<P, M, "query">;
  signal?: AbortSignal;
}

/** The backend refused a request or failed on it. */
export class ApiError extends Error {
  constructor(message: string, readonly status: number) {
    super(message);
  }
}

/** Message for a failed response: FastAPI's `detail` when there is one, else the status. */
export async function errorMessage(response: Response): Promise<string> {
  try {
    const { detail } = await response.json();
    if (typeof detail === "string" && detail) return detail;
    // Input that doesn't have the expected form is reported field by field
    if (Array.isArray(detail) && detail.length > 0) {
      return detail.map(({ loc, msg }) => `${(loc ?? []).slice(1).join(".")}: ${msg}`).join("; ");
    }
  } catch {
    // Not JSON (e.g. an error page from a proxy)
  }
  if (response.status === 413) return "That is too large for this server";
  // From a proxy that gets no answer from the backend; the codes above 519 are Cloudflare's
  if ([502, 503, 504].includes(response.status) || response.status >= 520) {
    return "The server isn't answering right now. Try again in a moment.";
  }
  return `Request failed (${response.status})`;
}

/** The types above have checked the parameters, so here they are just names and values. */
function address(path: string, params?: unknown, query?: unknown): string {
  const filled = path.replace(/\{(\w+)\}/g, (_, name) => encodeURIComponent(String((params as Record<string, unknown>)[name])));
  const search = new URLSearchParams(Object.entries(query ?? {}).filter(([, value]) => value != null).map(([name, value]) => [name, String(value)]));
  return `${API_BASE}${filled}${search.size > 0 ? `?${search}` : ""}`;
}

async function request(url: string, init: RequestInit) {
  const response = await fetch(url, { credentials: "include", ...init });
  if (!response.ok) throw new ApiError(await errorMessage(response), response.status);
  return response.json();
}

export async function getJson<P extends PathOf<"get">>(path: P, { params, query, signal }: Options<P, "get"> = {}): Promise<Answer<P, "get">> {
  return request(address(path, params, query), { signal });
}

export async function postJson<P extends PathOf<"post">>(
  path: P, body: Body<P>, signal?: AbortSignal, params?: Parameter<P, "post", "path">,
): Promise<Answer<P, "post">> {
  return request(address(path, params), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

/** For files, and the fields that go with them. */
export async function postForm<P extends PathOf<"post">>(path: P, form: FormData, params?: Parameter<P, "post", "path">): Promise<Answer<P, "post">> {
  return request(address(path, params), { method: "POST", body: form });
}

export async function deleteJson<P extends PathOf<"delete">>(path: P, params: Parameter<P, "delete", "path">): Promise<Answer<P, "delete">> {
  return request(address(path, params), { method: "DELETE" });
}

export async function uploadAudio(file: File, model: string): Promise<Schema["UploadResult"]> {
  const form = new FormData();
  form.append("file", file);
  form.append("model", model);
  return postForm("/upload", form);
}
