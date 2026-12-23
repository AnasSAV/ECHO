import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";
import { AudioPlayer } from "./AudioPlayer";

globalThis.ResizeObserver ??= class { observe() {} unobserve() {} disconnect() {} } as unknown as typeof ResizeObserver;

it("skips within the clip", () => {
  const onSeek = vi.fn();
  render(<AudioPlayer isPlaying={false} onPlayPause={vi.fn()} currentTime={1} duration={2.5} onSeek={onSeek} />);
  fireEvent.click(screen.getByRole("button", { name: "Back 2 seconds" }));
  fireEvent.click(screen.getByRole("button", { name: "Forward 2 seconds" }));
  expect(onSeek.mock.calls.map(call => call[0])).toEqual([0, 2.5]);
  expect(screen.getByRole("slider", { name: "Position in the clip" })).toHaveAttribute("aria-valuetext", "1.0 of 2.5 seconds");
});

it("offers nothing to press without a clip", () => {
  render(<AudioPlayer isPlaying={false} onPlayPause={vi.fn()} />);
  screen.getAllByRole("button").forEach(button => expect(button).toBeDisabled());
});
