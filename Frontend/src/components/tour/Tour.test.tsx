import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { wasTourSeen } from "@/lib/tour";
import { Tour } from "./Tour";

beforeEach(() => localStorage.clear());

it("walks through the panels and is shown only once", () => {
  const onClose = vi.fn(), onShowPanel = vi.fn();
  expect(wasTourSeen()).toBe(false);
  render(<Tour isOpen onClose={onClose} onShowPanel={onShowPanel} />);
  expect(screen.getByText("Welcome to ECHO")).toBeInTheDocument();
  while (screen.queryByRole("button", { name: "Next" })) fireEvent.click(screen.getByRole("button", { name: "Next" }));
  expect(onShowPanel.mock.calls.map(call => call[0])).toEqual(["files", "details", "analysis", "embeddings"]);
  fireEvent.click(screen.getByRole("button", { name: "Done" }));
  expect(onClose).toHaveBeenCalled();
  expect(wasTourSeen()).toBe(true);
});

it("shows the card above the shadow around what it explains", async () => {
  render(<><div data-tour="model" /><Tour isOpen onClose={vi.fn()} onShowPanel={vi.fn()} /></>);
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  const level = (selector: string) => Number(/\bz-\[?(\d+)/.exec(document.querySelector(selector)?.className ?? "")?.[1]);
  await waitFor(() => expect(level(".border-primary")).toBeGreaterThan(0));
  expect(level("[role=dialog]")).toBeGreaterThan(level(".border-primary"));
});

it("can be skipped", () => {
  const onClose = vi.fn();
  render(<Tour isOpen onClose={onClose} onShowPanel={vi.fn()} />);
  fireEvent.click(screen.getByRole("button", { name: "Skip" }));
  expect(onClose).toHaveBeenCalled();
  expect(wasTourSeen()).toBe(true);
});
