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

  it("sorts by a column, with files that have no value last", () => {
    render(<AudioDataTable {...props} predictionMap={{ "03-02.wav": "angry" }} />);
    const files = () => screen.getAllByRole("row").slice(1).map(row => row.textContent!.slice(0, 9));
    fireEvent.click(screen.getByRole("button", { name: "Duration" })); // numbers start with the largest
    expect(files()).toEqual(["03-01.wav", "03-02.wav"]);
    fireEvent.click(screen.getByRole("button", { name: "Duration" }));
    expect(files()).toEqual(["03-02.wav", "03-01.wav"]);
    fireEvent.click(screen.getByRole("button", { name: "Predicted Emotion" }));
    expect(files()).toEqual(["03-02.wav", "03-01.wav"]);
    fireEvent.click(screen.getByRole("button", { name: "Predicted Emotion" }));
    expect(files()).toEqual(["03-02.wav", "03-01.wav"]);
  });

  it("shows the page of a file picked elsewhere", () => {
    const many = Array.from({ length: 45 }, (_, i) => ({ filename: `${i}.wav`, emotion: "calm", duration: "1" }));
    const { rerender } = render(<AudioDataTable {...props} datasetMetadata={many} />);
    expect(screen.queryByText("41.wav")).not.toBeInTheDocument();
    rerender(<AudioDataTable {...props} datasetMetadata={many} selectedRow="41.wav" />);
    expect(screen.getByText("41.wav")).toBeInTheDocument();
    expect(screen.getByText("Page 3 of 3")).toBeInTheDocument();
  });

  it("compares with whatever reference the dataset has", () => {
    const rows = [{ filename: "c.wav", emotion: "angry", statement: "The surface is slick", duration: "2" }];
    const { rerender } = render(<AudioDataTable {...props} dataset="crema-d" datasetMetadata={rows} />);
    expect(screen.getByText("angry")).toBeInTheDocument();
    rerender(<AudioDataTable {...props} dataset="crema-d" datasetMetadata={rows} model="whisper-base" />);
    expect(screen.getByText("The surface is slick")).toBeInTheDocument();
    rerender(<AudioDataTable {...props} dataset="custom:mine" datasetMetadata={[{ filename: "d.wav", duration: "2" }]} />);
    expect(screen.queryByText(/Ground Truth/)).not.toBeInTheDocument();
  });

  it("shows which predictions are wrong, and only those on request", () => {
    const errors = { "03-01.wav": 0, "03-02.wav": 1 };
    const { rerender } = render(<AudioDataTable {...props} uploadedFiles={[upload]} errors={errors} />);
    expect(screen.getAllByRole("row").slice(1).map(row => /Correct|Wrong/.exec(row.textContent!)?.[0])).toEqual([undefined, "Correct", "Wrong"]);
    rerender(<AudioDataTable {...props} uploadedFiles={[upload]} errors={errors} onlyErrors />);
    expect(screen.getAllByRole("row")).toHaveLength(2);
    rerender(<AudioDataTable {...props} model="whisper-base" errors={{ "03-01.wav": 0.25 }} />);
    expect(screen.getByText("25%")).toBeInTheDocument();
  });
});
