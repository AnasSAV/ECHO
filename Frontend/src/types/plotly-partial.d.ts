// plotly.js partial-bundle entry points (the API matches the full "plotly.js" module)
declare module "plotly.js/lib/core" {
  import * as Plotly from "plotly.js";
  const core: typeof Plotly & { register(modules: unknown[]): void };
  export default core;
}
declare module "plotly.js/lib/scatter3d" {
  const trace: unknown;
  export default trace;
}
declare module "plotly.js/lib/surface" {
  const trace: unknown;
  export default trace;
}
