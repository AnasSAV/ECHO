// Plotly with only the trace types this app draws (scatter, scatter3d, surface).
// The full plotly.js bundle is several MB, mostly maps and chart types never used here.
import "./plotlyGlobals"; // must stay first: defines `global` for plotly.js
import createPlotlyComponent from "react-plotly.js/factory";
import Plotly from "plotly.js/lib/core";
import scatter3d from "plotly.js/lib/scatter3d";
import surface from "plotly.js/lib/surface";

Plotly.register([scatter3d, surface]); // scatter is part of core

/** Saves a drawn plot as a PNG, at twice its size on screen. */
export const savePlot = (plot: HTMLElement, filename: string) =>
  Plotly.downloadImage(plot, {
    format: "png", scale: 2, filename: filename.replace(/[^\w.-]+/g, "_"),
    width: plot.clientWidth, height: plot.clientHeight,
  });

const Plot = createPlotlyComponent(Plotly);
export default Plot;
