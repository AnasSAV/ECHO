// Some plotly.js source modules (e.g. has-hover) use Node's `global`, which browsers
// don't define. Imported before plotly.js so it exists when they are evaluated.
const g = globalThis as typeof globalThis & { global?: typeof globalThis };
if (typeof g.global === "undefined") {
  g.global = globalThis;
}

export {};
