import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { allModels, isEmotion, isOwn } from "@/lib/models";
import { OwnModelDialog } from "./OwnModelDialog";

const MB = 1024 ** 2;
const model = {
  id: "own:1", label: "emotions", task: "emotion", source: "ann/emotions", revision: "abc", state: "loading",
  done_bytes: 100 * MB, total_bytes: 400 * MB, error: null as string | null, labels: null as string[] | null,
};
const builtIn = { id: "whisper-base", label: "Whisper Base", task: "transcription", source: "openai/whisper-base", built_in: true, own: false };

/** What the server has, and what it was asked */
let own: typeof model | null;
let offered: boolean;
let refusal: string | null;
let sent: unknown[];

beforeEach(() => {
  own = null;
  offered = true;
  refusal = null;
  sent = [];
  localStorage.clear();
  vi.stubGlobal("fetch", async (url: string, init?: RequestInit) => {
    if (url.endsWith("/models")) return new Response(JSON.stringify(own?.state === "ready" ? [builtIn, { ...model, built_in: false, own: true }] : [builtIn]));
    if (init?.method === "POST") {
      sent.push(JSON.parse(String(init.body)));
      if (refusal) return new Response(JSON.stringify({ detail: refusal }), { status: 400 });
      own = { ...model };
    }
    if (init?.method === "DELETE") own = null;
    return new Response(JSON.stringify({ offered, max_mb: 4096, idle_minutes: 60, model: own }));
  });
});
afterEach(() => vi.unstubAllGlobals());

const open = async (inUse = "whisper-base") => {
  const onReady = vi.fn(), onRemoved = vi.fn();
  render(<OwnModelDialog model={inUse} onReady={onReady} onRemoved={onRemoved} />);
  fireEvent.click(await screen.findByRole("button", { name: /Own model|Loading model/ }));
  return { onReady, onRemoved };
};
const submit = (source: string, token = "") => {
  fireEvent.change(screen.getByLabelText(/^(Another m|M)odel$/), { target: { value: source } });
  fireEvent.change(screen.getByLabelText(/^Token/), { target: { value: token } });
  fireEvent.click(screen.getByRole("button", { name: "Add model" }));
};

it("adds a model, shows the download, and switches to the model when it is ready", async () => {
  const { onReady } = await open();
  submit(" ann/emotions ", "hf_secret");
  expect(await screen.findByText("100 of 400", { exact: false })).toBeInTheDocument();
  expect(sent).toEqual([{ source: "ann/emotions", token: "hf_secret" }]);
  expect(onReady).not.toHaveBeenCalled();

  own = { ...model, state: "ready", labels: ["angry", "sad"] };
  await waitFor(() => expect(onReady).toHaveBeenCalledWith("own:1"), { timeout: 3000 });
  expect(allModels().at(-1)).toMatchObject({ id: "own:1", label: "emotions" });
  expect([isOwn("own:1"), isEmotion("own:1"), isOwn("whisper-base")]).toEqual([true, true, false]);
  // The name is remembered for the next session, the token is not
  expect(Object.values(localStorage)).toEqual(["ann/emotions"]);
});

it("says why a model can't be used", async () => {
  refusal = "ann/x has no model.safetensors";
  await open();
  submit("ann/x");
  expect(await screen.findByRole("alert")).toHaveTextContent("ann/x has no model.safetensors");
  expect(sent).toEqual([{ source: "ann/x", token: null }]);
});

it("removes a model, and leaves it if it was in use", async () => {
  own = { ...model, state: "ready", labels: ["angry", "sad"] };
  const { onRemoved } = await open("own:1");
  expect(screen.getByText("It chooses between: angry, sad")).toBeInTheDocument();
  expect(screen.getByRole("button", { name: "In use" })).toBeDisabled();
  fireEvent.click(screen.getByRole("button", { name: "Remove emotions" }));
  await waitFor(() => expect(onRemoved).toHaveBeenCalled());
  await waitFor(() => expect(screen.queryByRole("region", { name: "Your model" })).toBeNull());
  await waitFor(() => expect(isOwn("own:1")).toBe(false));
});

it("explains a model that failed or went to sleep", async () => {
  own = { ...model, state: "asleep" };
  const { onReady } = await open();
  expect(screen.getByText(/left the server's memory/)).toBeInTheDocument();
  fireEvent.click(screen.getByRole("button", { name: "Use it" }));
  expect(onReady).toHaveBeenCalledWith("own:1");
});

it("isn't there when the server doesn't offer it", async () => {
  offered = false;
  render(<OwnModelDialog model="whisper-base" onReady={() => {}} onRemoved={() => {}} />);
  await new Promise(resolve => setTimeout(resolve, 50));
  expect(screen.queryByRole("button")).toBeNull();
});
