import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.resetModules();
});

describe("API_BASE", () => {
  it.each([true, false])("is the same-origin proxy path by default (dev: %s)", async dev => {
    vi.stubEnv("VITE_API_BASE_URL", "");
    vi.stubEnv("DEV", dev);
    const { API_BASE } = await import("./api");
    expect(API_BASE).toBe("/api");
  });

  it("uses VITE_API_BASE_URL when it is set", async () => {
    vi.stubEnv("VITE_API_BASE_URL", "https://echo.example.org");
    const { API_BASE } = await import("./api");
    expect(API_BASE).toBe("https://echo.example.org");
  });
});

describe("postJson", () => {
  it("throws the backend's detail, or the status when the body isn't JSON", async () => {
    const { postJson } = await import("./api");
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ detail: "No such file" }), { status: 404 }));
    await expect(postJson("/inferences/run", { model: "whisper-base" })).rejects.toThrow("No such file");
    vi.stubGlobal("fetch", async () => new Response("<html>too big</html>", { status: 413 }));
    await expect(postJson("/inferences/run", { model: "whisper-base" })).rejects.toThrow("Request failed (413)");
    const invalid = [{ type: "missing", loc: ["body", "model"], msg: "Field required" }];
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ detail: invalid }), { status: 422 }));
    await expect(postJson("/inferences/run", { model: "" })).rejects.toThrow("model: Field required");
  });

  it("fills in the parameters of a path and leaves out empty ones", async () => {
    const { getJson } = await import("./api");
    const asked: string[] = [];
    vi.stubGlobal("fetch", async (url: string) => { asked.push(url); return new Response("[]"); });
    await getJson("/{dataset}/metadata", { params: { dataset: "custom:a b" } });
    await getJson("/jobs/{job_id}", { params: { job_id: "x" }, query: { after: 3 } });
    await getJson("/jobs/{job_id}", { params: { job_id: "x" }, query: { after: undefined } });
    expect(asked).toEqual(["/api/custom%3Aa%20b/metadata", "/api/jobs/x?after=3", "/api/jobs/x"]);
  });
});
