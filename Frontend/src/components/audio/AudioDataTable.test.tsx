import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { AudioDataTable } from "./AudioDataTable";

const ravdess = [
  { filename: "03-01.wav", emotion: "neutral", actor: "16", duration: "3.74" },
  { filename: "03-02.wav", emotion: "calm", actor: "17", duration: "3.10" },
];
const upload = { file_id: "u1.wav", filename: "mine.wav", file_path: "uploads/u1.wav", message: "File uploaded successfully", duration: 2 };
const props = { selectedRow: null, onRowSelect: vi.fn(), searchQuery: "", model: "wav2vec2", dataset: "ravdess", datasetMetadata: ravdess };

describe("AudioDataTable", () => {
  it("searches file names and metadata", () => {
    const { rerender } = render(<AudioDataTable {...props} searchQuery="CALM" />);
    expect(screen.queryByText("03-01.wav")).not.toBeInTheDocument();
    expect(screen.getByText("03-02.wav")).toBeInTheDocument();

    rerender(<AudioDataTable {...props} searchQuery="nothing like this" />);
    expect(screen.getByText("No results.")).toBeInTheDocument();
  });

  it("lists uploads above the dataset and keeps the ground truth column", () => {
    const onRowSelect = vi.fn();
    render(<AudioDataTable {...props} onRowSelect={onRowSelect} uploadedFiles={[upload]} predictionMap={{ "u1.wav": "happy" }} />);
    const [, first] = screen.getAllByRole("row");
    expect(first).toHaveTextContent("mine.wav");
    expect(first).toHaveTextContent("happy");
    expect(first).toHaveTextContent("2.00s");
    expect(screen.getByText("Ground Truth Emotion")).toBeInTheDocument();
    fireEvent.click(first);
    expect(onRowSelect).toHaveBeenCalledWith("u1.wav");
  });

  it("tells a failed file from one that hasn't run", () => {
    render(<AudioDataTable {...props} inferenceStatus={{ "03-01.wav": "error" }} />);
    const [, first, second] = screen.getAllByRole("row");
    expect(first).toHaveTextContent("Failed");
    expect(second).not.toHaveTextContent("Failed");
  });
});
