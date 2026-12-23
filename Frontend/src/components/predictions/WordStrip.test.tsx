import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { TranscriptDiff } from "./TranscriptDiff";
import { WordStrip } from "./WordStrip";

it("plays and selects the word that is clicked", () => {
  const onSelect = vi.fn();
  const onPlay = vi.fn();
  render(<WordStrip words={[{ text: "hello", timestamp: [0, 0.4] }, { text: "there", timestamp: [0.4, 0.9] }]} selected={0} onSelect={onSelect} onPlay={onPlay} />);
  expect(screen.getByRole("button", { name: "hello" })).toHaveAttribute("aria-pressed", "true");
  fireEvent.click(screen.getByRole("button", { name: "there" }));
  expect(onSelect).toHaveBeenLastCalledWith(1);
  expect(onPlay).toHaveBeenCalledWith(0.4, 0.9);
  fireEvent.click(screen.getByRole("button", { name: "Whole transcript" }));
  expect(onSelect).toHaveBeenLastCalledWith(null);
});

it("marks the kinds of error without relying on colour", () => {
  render(<TranscriptDiff steps={[
    { kind: "equal", reference: "a", predicted: "a" }, { kind: "wrong", reference: "dog", predicted: "dock" },
    { kind: "missing", reference: "big", predicted: null }, { kind: "extra", reference: null, predicted: "uh" },
  ]} />);
  expect(screen.getByText("−big")).toBeInTheDocument();
  expect(screen.getByText("+uh")).toBeInTheDocument();
  expect(screen.getByText("dog").tagName).toBe("S");
  expect(screen.getByText(/1 missing/)).toBeInTheDocument();
});
