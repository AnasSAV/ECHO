import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";

vi.mock("./plotlyBundle", () => ({
  default: () => {
    throw new Error("WebGL not available");
  },
}));

import Plot from "./Plot";

describe("Plot", () => {
  it("contains a chart failure instead of unmounting the page", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    render(
      <div>
        <p>rest of the app</p>
        <Plot data={[]} layout={{}} />
      </div>,
    );
    expect(await screen.findByText(/Chart could not be displayed: WebGL not available/)).toBeInTheDocument();
    expect(screen.getByText("rest of the app")).toBeInTheDocument();
  });
});
