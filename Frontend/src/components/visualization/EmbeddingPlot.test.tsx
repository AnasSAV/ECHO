import { act, render, screen } from "@testing-library/react";
import { useState } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";

const embeddingState = vi.hoisted(() => ({
  current: { embeddingData: null as unknown, isLoading: false, error: null as string | null },
}));

vi.mock("../../contexts/EmbeddingContext", () => ({
  useEmbedding: () => embeddingState.current,
}));

// Records what would be plotted instead of drawing with WebGL
interface PlotProps {
  data: Array<{ x: number[]; type: string }>;
  onSelected: (event: unknown) => void;
}
const plotted = vi.hoisted(() => ({ props: [] as PlotProps[] }));
vi.mock("./Plot", () => ({
  default: (props: PlotProps) => {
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

  it("keeps a selection when the plot redraws, and leaves out the origin marker", () => {
    embeddingState.current.embeddingData = {
      reduced_embeddings: [{ filename: "a.wav", coordinates: [1, 2] }],
    };
    const onSelectionChange = vi.fn();
    render(<EmbeddingPlot onSelectionChange={onSelectionChange} />);
    const { onSelected } = plotted.props.at(-1)!;
    const range = { x: [0, 2], y: [0, 3] };
    act(() => {
      onSelected({ points: [{ customdata: ["a.wav", "center"] }, { x: 0, y: 0 }], range });
      onSelected({ points: [] }); // sent by Plotly on redraw
      onSelected(undefined);
    });
    expect(onSelectionChange.mock.calls).toEqual([[["a.wav"]]]);

    act(() => onSelected({ points: [], range })); // the user selected an empty area
    expect(onSelectionChange).toHaveBeenLastCalledWith([]);
  });
});
