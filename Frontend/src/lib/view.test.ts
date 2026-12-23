import { beforeEach, expect, it } from "vitest";
import { deleteView, parseView, savedViews, saveView, viewQuery } from "./view";

const models = ["whisper-base", "wav2vec2"];
beforeEach(() => localStorage.clear());

it("a link describes the view it was made from", () => {
  const view = { model: "wav2vec2", dataset: "custom:my set", file: "a & b.wav", tab: "results", word: 3 };
  expect(parseView(viewQuery(view), models)).toEqual(view);
});

it("falls back to the defaults for what a link gets wrong", () => {
  expect(parseView("?model=nope&word=x&file=a.wav", models)).toEqual({ model: "whisper-base", dataset: "common-voice", file: "a.wav" });
  expect(parseView("?word=2", models).word).toBeUndefined();
});

it("keeps one view per name, and survives damaged storage", () => {
  saveView({ name: "one", query: "?a" });
  expect(saveView({ name: "one", query: "?b" })).toEqual([{ name: "one", query: "?b" }]);
  expect(deleteView("one")).toEqual([]);
  localStorage.setItem("echo.savedViews", "{broken");
  expect(savedViews()).toEqual([]);
});
