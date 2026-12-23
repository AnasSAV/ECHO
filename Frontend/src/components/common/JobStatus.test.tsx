import { act, render, screen } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { JobStatus } from "./JobStatus";

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

it("does not count the loading of the model in the time that is left", () => {
  const { rerender } = render(<JobStatus label="Predicting" done={0} total={101} />);
  act(() => { vi.advanceTimersByTime(20_000); });
  rerender(<JobStatus label="Predicting" done={1} total={101} />);
  expect(screen.getByText("1 of 101")).toBeInTheDocument();
  act(() => { vi.advanceTimersByTime(5000); });
  rerender(<JobStatus label="Predicting" done={51} total={101} />);
  expect(screen.getByText("51 of 101 · about 5 s left")).toBeInTheDocument();
});
