import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { ClipTimeline } from "./ClipTimeline";

const props = {
  filename: "t", duration: 4, samples: null, hasWords: true, wordIndex: null,
  words: [{ text: " hello", timestamp: [1, 2] as [number, number] }, { text: " world", timestamp: [3, 4] as [number, number] }],
  saliency: { spans: [{ start: 1, end: 2, value: 1 }], note: "", analysed: 4 },
  attention: { spans: [{ start: 0, end: 4, value: 0.03 }], note: "", analysed: 4 },
  onWordChange: vi.fn(), onPlay: vi.fn(),
};

it("can be read and played with the keyboard", () => {
  render(<ClipTimeline {...props} />);
  const timeline = screen.getByRole("slider", { name: "Position in the clip" });
  fireEvent.keyDown(timeline, { key: "ArrowRight", shiftKey: true });
  fireEvent.keyDown(timeline, { key: "ArrowRight" });
  expect(timeline).toHaveAttribute("aria-valuetext", "1.10 s · “hello” · saliency 100% · attention 3.00%");
  fireEvent.keyDown(timeline, { key: "Enter" });
  expect(props.onPlay).toHaveBeenCalledWith(1.1, 4);
  fireEvent.keyDown(timeline, { key: "End" });
  expect(timeline).toHaveAttribute("aria-valuenow", "4");
});

it("says which rows are still being computed", () => {
  render(<ClipTimeline {...props} words={null} saliency={{ spans: null, note: "Computing…", analysed: 4 }} />);
  expect(screen.getByText("Computing…")).toBeInTheDocument();
  expect(screen.getByText("Listening for words…")).toBeInTheDocument();
});
