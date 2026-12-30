import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { beforeEach, expect, it, vi } from "vitest";
import { AssistantProvider } from "@/contexts/AssistantContext";
import { getJson } from "@/lib/api";
import { resultAttachment, tableAttachment } from "@/lib/assistant";
import { AskButton } from "./AskButton";
import { AssistantPanel } from "./AssistantPanel";

vi.mock("@/lib/api", async (original) => ({ ...(await original<typeof import("@/lib/api")>()), getJson: vi.fn() }));

const view = { model: "whisper-base", dataset: "common-voice", tab: "results" };
const fetched = vi.fn();
const onOpenView = vi.fn();

/** An answer that arrives in pieces which don't respect the borders between events */
function answers(...events: object[]) {
  const text = `: still here\n\n${events.map(event => `data: ${JSON.stringify(event)}\n\n`).join("")}`;
  const bytes = new TextEncoder().encode(text);
  fetched.mockResolvedValueOnce(new Response(new ReadableStream({
    start(controller) {
      for (let i = 0; i < bytes.length; i += 11) controller.enqueue(bytes.slice(i, i + 11));
      controller.close();
    },
  })));
}
const DONE = { type: "done", unsupported: [], from_picture: false, cut_off: false };
const SOURCE = { type: "source", number: 1, title: "Results of Whisper Base", tool: "dataset_results", arguments: { model: "whisper-base", dataset: "librispeech" } };
const lastBody = () => JSON.parse(fetched.mock.lastCall![1].body);

async function openPanel() {
  render(
    <AssistantProvider view={view}>
      <AskButton about="these results" attachment={() => resultAttachment("My results", "dataset_results", { model: "whisper-base" })} />
      <AskButton about="this chart" attachment={() => tableAttachment("My chart", { columns: ["a", "b"], rows: [[1, 2.5]] })} />
      <AssistantPanel view={view} onOpenView={onOpenView} />
    </AssistantProvider>,
  );
  fireEvent.click(await screen.findByRole("button", { name: "Ask about these results" }));
  return screen.findByRole("complementary", { name: "Assistant" });
}
const askFor = (text: string) => {
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: text } });
  fireEvent.keyDown(screen.getByLabelText("Your question"), { key: "Enter" });
};

beforeEach(() => {
  vi.stubGlobal("fetch", fetched);
  fetched.mockReset();
  onOpenView.mockReset();
  vi.mocked(getJson).mockResolvedValue({ offered: true, ready: true, model: "A model" } as never);
});

it("shows nothing on servers without an assistant", async () => {
  vi.mocked(getJson).mockResolvedValue({ offered: false, ready: false, model: "" } as never);
  render(<AssistantProvider view={view}><AskButton about="x" attachment={() => null} /><AssistantPanel view={view} onOpenView={onOpenView} /></AssistantProvider>);
  await waitFor(() => expect(getJson).toHaveBeenCalled());
  expect(screen.queryByRole("button")).toBeNull();
});

it("answers with sources that open what they are about", async () => {
  const panel = await openPanel();
  answers({ type: "step", title: "Results" }, { type: "text", text: "Let me look" }, { type: "clear" }, SOURCE,
    { type: "text", text: "It makes **few** mistakes, " }, { type: "text", text: "8.7% [1]. Also [7]." }, DONE);
  askFor("How good is it?");
  expect(await within(panel).findByText("few")).toHaveProperty("tagName", "STRONG");
  await within(panel).findByRole("button", { name: "Copy" });
  expect(within(panel).queryByText(/Let me look/)).toBeNull();
  expect(within(panel).queryByText(/7/)).toHaveTextContent("8.7%"); // a source that doesn't exist is left out
  fireEvent.click(within(panel).getByRole("button", { name: "Source 1: Results of Whisper Base" }));
  expect(onOpenView).toHaveBeenCalledWith("?model=whisper-base&dataset=librispeech&tab=results");
  expect(lastBody()).toMatchObject({ view, messages: [{ role: "user", text: "How good is it?" }],
    attachments: [{ kind: "result", name: "My results", tool: "dataset_results", arguments: { model: "whisper-base" } }] });
  expect(lastBody().attachments[0]).not.toHaveProperty("id");
});

it("keeps attachments for the next question, and sends what was said before", async () => {
  const panel = await openPanel();
  fireEvent.click(screen.getByRole("button", { name: "Ask about this chart" }));
  fireEvent.click(await within(panel).findByRole("button", { name: "Remove My results" }));
  answers({ type: "text", text: "One." }, DONE);
  askFor("First?");
  await within(panel).findByText("One.");
  await within(panel).findByRole("button", { name: "Copy" });
  answers({ type: "text", text: "Two." }, DONE);
  askFor("Second?");
  await within(panel).findByText("Two.");
  expect(lastBody().messages.map((m: { text: string }) => m.text)).toEqual(["First?", "One.", "Second?"]);
  expect(lastBody().attachments).toEqual([expect.objectContaining({ kind: "file", name: "My chart.csv", note: "ECHO's results tab, with model whisper-base and dataset common-voice", content: "a,b\r\n1,2.5\r\n" })]);
});

it("points out numbers without a source", async () => {
  const panel = await openPanel();
  answers({ type: "text", text: "About 91%." }, { ...DONE, unsupported: ["91%"] });
  askFor("How good is it?");
  expect(await within(panel).findByText(/91%: this number is in none of the sources/)).toBeInTheDocument();
});

it("says what went wrong", async () => {
  const panel = await openPanel();
  answers({ type: "error", message: "The assistant is too busy." });
  askFor("One?");
  expect(await within(panel).findByRole("alert")).toHaveTextContent("The assistant is too busy.");
  answers({ type: "text", text: "Half an" });
  askFor("Two?");
  expect(await within(panel).findByText(/connection was lost/)).toBeInTheDocument();
  // Failed answers aren't part of the conversation
  expect(lastBody().messages).toHaveLength(1);
});

it("can be stopped", async () => {
  const panel = await openPanel();
  fetched.mockImplementationOnce((_, { signal }) => new Promise((_, reject) => signal.addEventListener("abort", () => reject(new Error("aborted")))));
  askFor("How good is it?");
  fireEvent.click(await within(panel).findByRole("button", { name: "Stop" }));
  expect(await within(panel).findByText("Stopped.")).toBeInTheDocument();
});

it("refuses files it can't read", async () => {
  const panel = await openPanel();
  const add = (file: File) => fireEvent.change(within(panel).getByLabelText("Files to attach"), { target: { files: [file] } });
  add(new File(["x"], "clip.wav", { type: "audio/wav" }));
  add(new File(["a,b"], "table.csv", { type: "text/csv" }));
  expect(await within(panel).findByText("table.csv")).toBeInTheDocument();
  expect(within(panel).queryByText("clip.wav")).toBeNull();
});
