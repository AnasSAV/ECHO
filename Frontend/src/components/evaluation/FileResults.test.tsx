import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { FileResults } from "./FileResults";

const file = (filename: string, predicted: string) =>
  ({ filename, reference: "okay", predicted, word_error_rate: 1, words: 1, wrong_words: 1, missing_words: 0, extra_words: 0 });

it("shortens transcripts in which the model repeats itself", () => {
  render(<FileResults task="transcription" files={[file("a.wav", " short one"), file("b.wav", "thank you ".repeat(200)), file("c.wav", "")]} />);
  expect(screen.getByText("short one")).toBeInTheDocument();
  expect(screen.getByText("… and 340 more words")).toBeInTheDocument();
  expect(screen.getByText("nothing")).toBeInTheDocument();
});
