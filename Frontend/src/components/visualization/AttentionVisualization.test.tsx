import { render, screen } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { postJson } from "@/lib/api";
import { AttentionVisualization } from "./AttentionVisualization";

vi.mock("@/lib/api", async (original) => ({ ...(await original<typeof import("@/lib/api")>()), postJson: vi.fn() }));

const words = ["the", "cat", "the"];
const weights = [[0.5], [0.04, 0.3], [0.02, 0.08, 0.4]];
const times = words.map((_, i): [number, number] => [i, i + 1]);

const response = {
  model: "whisper-base",
  attention_pairs: weights.flatMap((row, i) => row.map((attention_weight, j) => ({
    from_word: words[i], to_word: words[j], from_index: i, to_index: j,
    from_time: times[i], to_time: times[j], attention_weight,
  }))),
  start_token_attention: [0.5, 0.66, 0.5],
  timestamp_attention: [{ time: 0, attention: 0.1 }],
  attention_in_clip: 0.1,
  total_duration: 45,
  analysed_duration: 30,
  word_chunks: words.map((text, i) => ({ text, timestamp: times[i] })),
  sequence_length: 8,
};

describe("AttentionVisualization", () => {
  beforeEach(() => vi.mocked(postJson).mockResolvedValue(response as never));

  it("keeps repeated words apart and leaves out words that come later", async () => {
    render(<AttentionVisualization selectedFile="a.mp3" dataset="common-voice" model="whisper-base" />);
    // Row 3 is the second "the": its link to "cat" is the strongest one, so it has the full colour
    const cell = await screen.findByTitle("the → cat: 8.00%");
    expect(cell.style.backgroundColor).toBe("rgb(14, 61, 126)");
    expect(screen.getByTitle("the → the: 2.00%")).toBeInTheDocument();
    expect(screen.getByTitle("cat → the: 4.00%")).toBeInTheDocument();
    expect(screen.getAllByTitle("cat comes after the")).toHaveLength(1);
    expect(screen.getByTitle("cat → start of the transcript: 66.00%")).toBeInTheDocument();
  });

  it("says when only part of the clip was analysed", async () => {
    render(<AttentionVisualization selectedFile="a.mp3" dataset="common-voice" model="whisper-base" />);
    expect(await screen.findByText(/first 30 s of 45 s/)).toBeInTheDocument();
  });
});
