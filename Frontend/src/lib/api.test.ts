import { afterEach, describe, expect, it, vi } from "vitest";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.resetModules();
});

describe("API_BASE", () => {
  it("goes through the dev-server proxy in development", async () => {
    vi.stubEnv("VITE_API_BASE_URL", "");
    vi.stubEnv("DEV", true);
    const { API_BASE } = await import("./api");
    expect(API_BASE).toBe("/api");
  });

  it("uses VITE_API_BASE_URL when it is set", async () => {
    vi.stubEnv("VITE_API_BASE_URL", "https://echo.example.org");
    const { API_BASE } = await import("./api");
    expect(API_BASE).toBe("https://echo.example.org");
  });

  it("falls back to the local backend in a production build", async () => {
    vi.stubEnv("VITE_API_BASE_URL", "");
    vi.stubEnv("DEV", false);
    const { API_BASE } = await import("./api");
    expect(API_BASE).toBe("http://localhost:8000");
  });
});
