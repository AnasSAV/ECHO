import { afterEach, describe, expect, it, vi } from "vitest";

// Browsers have no Node-style `global`; some plotly.js dependencies (has-hover) use it.
const g = globalThis as { global?: unknown };
const nodeGlobal = g.global;

afterEach(() => {
  g.global = nodeGlobal;
  vi.resetModules();
});

describe("plotlyBundle", () => {
  it("loads without a Node `global`, as in a browser", async () => {
    delete g.global;
    expect(typeof (globalThis as { global?: unknown }).global).toBe("undefined");
    const mod = await import("./plotlyBundle");
    expect(mod.default).toHaveProperty("$$typeof"); // a React component
  }, 30000);
});
