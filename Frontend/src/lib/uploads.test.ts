import { describe, expect, it } from "vitest";
import { errorMessage } from "./api";
import { inBatches } from "./uploads";

const files = (...sizes: number[]) => sizes.map((size, id) => ({ id, size }));
const ids = (batches: { id: number }[][]) => batches.map(batch => batch.map(({ id }) => id));

describe("inBatches", () => {
  it("keeps every request below the limit, and the files in order", () => {
    expect(ids(inBatches(files(40, 40, 40, 90, 10), 100))).toEqual([[0, 1], [2], [3, 4]]);
  });

  it("sends a file that is too large by itself alone, so that the server can refuse just that one", () => {
    expect(ids(inBatches(files(10, 500, 10), 100))).toEqual([[0], [1], [2]]);
  });

  it("limits the number of files", () => {
    expect(ids(inBatches(files(1, 1, 1, 1, 1), 100, 2))).toEqual([[0, 1], [2, 3], [4]]);
  });

  it("has nothing to send without files", () => {
    expect(inBatches([])).toEqual([]);
  });
});

describe("errors from a proxy", () => {
  it.each([[413, /too large/], [524, /isn't answering/], [502, /isn't answering/]])("explains a %i page", async (status, expected) => {
    expect(await errorMessage(new Response("<html>error</html>", { status }))).toMatch(expected);
  });

  it("prefers what the backend says", async () => {
    expect(await errorMessage(Response.json({ detail: "At most 5 minutes" }, { status: 413 }))).toBe("At most 5 minutes");
  });
});
