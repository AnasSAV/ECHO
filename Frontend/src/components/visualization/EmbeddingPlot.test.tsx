import { render, screen } from "@testing-library/react";
import { useState } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const embeddingState = vi.hoisted(() => ({
  current: { embeddingData: null as unknown, isLoading: false, error: null as string | null },
}));

vi.mock("../../contexts/EmbeddingContext", () => ({
  useEmbedding: () => embeddingState.current,
}));

// Records what would be plotted instead of drawing with WebGL
const plotted = vi.hoisted(() => ({ props: [] as Array<{ data: Array<{ x: number[]; type: string }> }> }));
vi.mock("./Plot", () => ({
  default: (props: { data: Array<{ x: number[]; type: string }> }) => {
    plotted.props.push(props);
    return <div data-testid="plot" />;
  },
}));

import { EmbeddingPlot } from "./EmbeddingPlot";

describe("EmbeddingPlot", () => {
  beforeEach(() => {
    plotted.props = [];
    embeddingState.current = { embeddingData: null, isLoading: false, error: null };
  });

  it("plots nothing and says so when there are no embeddings", () => {
    render(<EmbeddingPlot />);
    expect(screen.getByText(/No embeddings to plot yet/)).toBeInTheDocument();
    expect(screen.queryByTestId("plot")).not.toBeInTheDocument();
  });

  it("plots exactly the reduced embeddings it is given", () => {
    embeddingState.current.embeddingData = {
      reduced_embeddings: [
        { filename: "a.wav", coordinates: [1, 2] },
        { filename: "b.wav", coordinates: [3, 4] },
      ],
    };
    render(<EmbeddingPlot />);
    expect(screen.getByTestId("plot")).toBeInTheDocument();
    const trace = plotted.props.at(-1)!.data[0];
    expect(trace.type).toBe("scatter");
    expect(trace.x).toEqual([1, 3]);
  });

  it("shows the loading and error states", () => {
    embeddingState.current.isLoading = true;
    const { rerender } = render(<EmbeddingPlot />);
    expect(screen.getByText("Loading embeddings...")).toBeInTheDocument();

    embeddingState.current = { embeddingData: null, isLoading: false, error: "boom" };
    rerender(<EmbeddingPlot />);
    expect(screen.getByText("boom")).toBeInTheDocument();
  });

  it("reports the angle selection without re-render loops", () => {
    embeddingState.current.embeddingData = {
      reduced_embeddings: [{ filename: "a.wav", coordinates: [1, 2, 3] }],
    };
    const Parent = () => {
      const [selected, setSelected] = useState<string[]>([]);
      return <><EmbeddingPlot is3D onAngleRangeSelect={setSelected} /><p>{selected.length} selected</p></>;
    };
    render(<Parent />);
    expect(screen.getByText("0 selected")).toBeInTheDocument();
    expect(plotted.props.at(-1)!.data[0].type).toBe("scatter3d");
  });
});
