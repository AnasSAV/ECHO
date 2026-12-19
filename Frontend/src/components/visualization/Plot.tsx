import { lazy, Suspense } from "react";
import type { PlotParams } from "react-plotly.js";

// Plotly is loaded in its own chunk, so the rest of the app renders without waiting for it
const LazyPlot = lazy(() => import("./plotlyBundle"));

export default function Plot(props: PlotParams) {
  return (
    <Suspense
      fallback={
        <div className="h-full w-full flex items-center justify-center text-xs text-muted-foreground">
          Loading chart…
        </div>
      }
    >
      <LazyPlot {...props} />
    </Suspense>
  );
}
