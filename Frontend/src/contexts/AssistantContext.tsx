import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { toast } from "sonner";
import { getJson } from "@/lib/api";
import { askAssistant, type AssistantStatus, type AssistantView, type Attachment, type Source } from "@/lib/assistant";

export interface Exchange {
  id: number;
  question: string;
  /** Names of what was attached */
  attached: string[];
  view: AssistantView;
  answer: string;
  /** What is being looked up, or was */
  steps: string[];
  sources: Source[];
  state: "running" | "done" | "stopped" | "failed";
  error?: string;
  /** Numbers that none of the sources has */
  unsupported: string[];
  cutOff: boolean;
}

export interface AttachedItem extends Attachment {
  id: number;
  /** A question about it has been asked */
  isUsed: boolean;
}

/** A chart or result on the page that can be asked about */
export interface Offer {
  title: string;
  add: () => void;
  element: HTMLElement;
}

interface Assistant {
  /** Null as long as nothing is known, and on servers without an assistant */
  status: AssistantStatus | null;
  view: AssistantView;
  isOpen: boolean;
  /** Counts up whenever the question field should get the focus */
  focusRequest: number;
  open: () => void;
  close: () => void;
  attachments: AttachedItem[];
  attach: (attachment: Attachment) => void;
  detach: (id: number) => void;
  /** Called by everything on the page that can be asked about; returns how to take it back */
  offer: (id: string, offer: Offer) => () => void;
  /** What can be asked about right now, in the order of the page */
  offers: () => Offer[];
  exchanges: Exchange[];
  ask: (question: string) => void;
  stop: () => void;
  startOver: () => void;
}

export const MOST_ATTACHMENTS = 8;
const EARLIER = 6;

const nothing = () => {};
const AssistantContext = createContext<Assistant>({
  status: null, view: {}, isOpen: false, focusRequest: 0, open: nothing, close: nothing, attachments: [], attach: nothing, detach: nothing,
  offer: () => nothing, offers: () => [],  exchanges: [], ask: nothing, stop: nothing, startOver: nothing,
});

export const useAssistant = () => useContext(AssistantContext);

/** The conversation with the assistant. It lives in this page only: the server keeps nothing of it. */
export const AssistantProvider = ({ view, children }: { view: AssistantView; children: ReactNode }) => {
  const [status, setStatus] = useState<AssistantStatus | null>(null);
  const [isOpen, setIsOpen] = useState(false);
  const [focusRequest, setFocusRequest] = useState(0);
  const [attachments, setAttachments] = useState<AttachedItem[]>([]);
  const [exchanges, setExchanges] = useState<Exchange[]>([]);
  const controller = useRef<AbortController | null>(null);
  const nextId = useRef(1);
  useEffect(() => () => controller.current?.abort(), []);

  // Again on opening, as its language model may have been started or stopped
  useEffect(() => {
    let isCurrent = true;
    getJson("/assistant")
      .then(answer => { if (isCurrent) setStatus(answer.offered ? answer : null); })
      .catch(nothing); // then there are simply no buttons for it
    return () => { isCurrent = false; };
  }, [isOpen]);

  const open = useCallback(() => {
    setIsOpen(true);
    setFocusRequest(n => n + 1);
  }, []);
  const close = useCallback(() => setIsOpen(false), []);

  const attached = useRef(attachments);
  attached.current = attachments;
  const attach = useCallback((attachment: Attachment) => {
    // What was asked about before makes room: "this" in the next question means what was added last
    const others = attached.current.filter(a => !a.isUsed && a.name !== attachment.name);
    if (others.length >= MOST_ATTACHMENTS) {
      toast.error(`You can ask about up to ${MOST_ATTACHMENTS} things at once. Remove one first.`);
    } else {
      attached.current = [...others, { ...attachment, id: nextId.current++, isUsed: false }];
      setAttachments(attached.current);
    }
    open();
  }, [open]);
  const detach = useCallback((id: number) => setAttachments(before => before.filter(a => a.id !== id)), []);

  const offered = useRef(new Map<string, Offer>());
  const offer = useCallback((id: string, one: Offer) => {
    offered.current.set(id, one);
    return () => { offered.current.delete(id); };
  }, []);
  const offers = useCallback(() => [...offered.current.values()]
    .sort((a, b) => (a.element.compareDocumentPosition(b.element) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1)), []);

  const latest = useRef({ view, exchanges });
  latest.current = { view, exchanges };
  const ask = useCallback(async (question: string) => {
    controller.current?.abort();
    const { signal } = (controller.current = new AbortController());
    const { view, exchanges } = latest.current;
    const id = nextId.current++;
    const change = (update: (exchange: Exchange) => Partial<Exchange>) =>
      setExchanges(all => all.map(exchange => (exchange.id === id ? { ...exchange, ...update(exchange) } : exchange)));
    setExchanges([...exchanges, {
      id, question, attached: attached.current.map(a => a.name), view, answer: "", steps: [], sources: [], state: "running",
      unsupported: [], cutOff: false,
    }]);
    const asked = attached.current.map(({ id: _, isUsed: __, ...attachment }) => attachment);
    attached.current = attached.current.map(attachment => ({ ...attachment, isUsed: true }));
    setAttachments(attached.current);
    try {
      const earlier = exchanges.filter(e => e.state === "done").slice(-EARLIER)
        .flatMap(e => [{ role: "user" as const, text: e.question, sources: [] },
          { role: "assistant" as const, text: e.answer.slice(0, 20_000), sources: e.sources.slice(0, 20).map(s => s.title.slice(0, 300)) }]);
      const events = askAssistant({
        messages: [...earlier, { role: "user", text: question, sources: [] }], view,
        attachments: asked,
      }, signal);
      let isFinished = false;
      for await (const event of events) {
        if (event.type === "text") change(e => ({ answer: e.answer + event.text }));
        else if (event.type === "clear") change(() => ({ answer: "" }));
        else if (event.type === "step") change(e => ({ steps: [...e.steps, event.title] }));
        else if (event.type === "source") {
          const { type: _, ...source } = event;
          change(e => ({ sources: [...e.sources, source] }));
        } else if (event.type === "done") {
          isFinished = true;
          change(() => ({ state: "done", unsupported: event.unsupported, cutOff: event.cut_off }));
        } else if (event.type === "error") {
          isFinished = true;
          change(() => ({ state: "failed", error: event.message }));
        }
      }
      if (!isFinished) throw new Error("The connection was lost before the answer was complete. Ask again.");
    } catch (error) {
      if (signal.aborted) change(() => ({ state: "stopped" }));
      else change(() => ({ state: "failed", error: error instanceof Error ? error.message : "Unknown error" }));
    }
  }, []);
  const stop = useCallback(() => controller.current?.abort(), []);
  const startOver = useCallback(() => {
    controller.current?.abort();
    setExchanges([]);
    setAttachments([]);
    setFocusRequest(n => n + 1);
  }, []);

  const value = useMemo(() => ({ status, view, isOpen, focusRequest, open, close, attachments, attach, detach, offer, offers, exchanges, ask, stop, startOver }),
    [status, view, isOpen, focusRequest, open, close, attachments, attach, detach, offer, offers, exchanges, ask, stop, startOver]);
  return <AssistantContext.Provider value={value}>{children}</AssistantContext.Provider>;
};
