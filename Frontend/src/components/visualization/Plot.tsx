import { Component, lazy, Suspense, type ReactNode } from "react";
import type { PlotParams } from "react-plotly.js";

// Plotly is loaded in its own chunk, so the rest of the app renders without waiting for it
const LazyPlot = lazy(() => import("./plotlyBundle"));

// A chart that fails to load or draw shows a message instead of unmounting the whole app
class PlotErrorBoundary extends Component<{ children: ReactNode }, { error: Error | null }> {
  state = { error: null as Error | null };

  static getDerivedStateFromError(error: Error) {
    return { error };
  }

  componentDidCatch(error: Error) {
    console.error("Chart failed:", error);
  }

  render() {
    if (this.state.error) {
      return (
        <div className="h-full w-full flex items-center justify-center p-4 text-xs text-red-500 text-center">
          Chart could not be displayed: {this.state.error.message}
        </div>
      );
    }
    return this.props.children;
  }
}

export default function Plot(props: PlotParams) {
  return (
    <PlotErrorBoundary>
      <Suspense
        fallback={
          <div className="h-full w-full flex items-center justify-center text-xs text-muted-foreground">
            Loading chart…
          </div>
        }
      >
        <LazyPlot {...props} />
      </Suspense>
    </PlotErrorBoundary>
  );
}
