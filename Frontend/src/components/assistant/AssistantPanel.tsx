import { useEffect, useRef, useState, type ClipboardEvent, type DragEvent, type FormEvent } from "react";
import { ArrowUp, ChartNoAxesColumn, Check, Copy, FileText, Image, Loader2, Paperclip, Plus, Square, TriangleAlert, X } from "lucide-react";
import { toast } from "sonner";
import { HelpTip } from "@/components/common/HelpTip";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { useAssistant, type Exchange } from "@/contexts/AssistantContext";
import { useIsNarrow } from "@/hooks/useMediaQuery";
import { ACCEPTED_FILES, fileAttachment, sourceView, type AssistantView, type Attachment, type Source } from "@/lib/assistant";
import { isTranscription } from "@/lib/models";
import { AnswerText } from "./AnswerText";

const KIND_ICONS: Record<Attachment["kind"], typeof FileText> = { result: ChartNoAxesColumn, file: FileText, picture: Image };

function suggestions(view: AssistantView, hasAttachments: boolean): string[] {
  if (hasAttachments) return ["Explain this in simple words", "What stands out here?", "How sure can I be of this?"];
  const hasDataset = !!view.dataset && view.dataset !== "custom";
  return [
    ...(view.file ? ["Why did the model give this output for the selected clip?"] : []),
    ...(hasDataset ? [
      "How good is this model on this dataset?",
      isTranscription(view.model ?? "") ? "Does it make more mistakes for some people than for others?" : "Which emotions does it mix up?",
      "Which other model is better here?",
    ] : ["What can I do with my own recordings?"]),
    "How do I read a saliency chart?",
  ].slice(0, 4);
}

const SourceNumber = ({ source, number, onOpen }: { source?: Source; number: number; onOpen: (() => void) | null }) => {
  const style = "mx-0.5 inline-flex h-4 min-w-4 items-center justify-center rounded bg-primary/10 px-1 align-text-bottom text-[11px] font-medium leading-none text-primary";
  if (!source) return null; // the model made it up
  return onOpen
    ? <button type="button" className={`${style} hover:bg-primary/20 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring`} title={source.title} aria-label={`Source ${number}: ${source.title}`} onClick={onOpen}>{number}</button>
    : <span className={style} title={source.title} aria-label={`Source ${number}: ${source.title}`}>{number}</span>;
};

const Answer = ({ exchange, onOpenView }: { exchange: Exchange; onOpenView: (query: string) => void }) => {
  const { answer, steps, sources, state, error, unsupported, fromPicture, cutOff, view } = exchange;
  const [isCopied, setIsCopied] = useState(false);
  const opener = (source: Source | undefined) => {
    const query = source && sourceView(source, view);
    return query ? () => onOpenView(query) : null;
  };
  const copy = async () => {
    try {
      const list = sources.map(({ number, title }) => `[${number}] ${title}`).join("\n");
      await navigator.clipboard.writeText(list ? `${answer}\n\n${list}` : answer);
      setIsCopied(true);
      setTimeout(() => setIsCopied(false), 2000);
    } catch {
      toast.error("The browser did not allow copying.");
    }
  };

  return (
    <div className="space-y-2 text-xs" aria-busy={state === "running"}>
      {state === "running" && !answer && (
        <p className="mb-0 flex items-center gap-2 text-xs text-muted-foreground" role="status">
          <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-primary" aria-hidden />
          {steps.length > 0 ? `Looking at: ${steps[steps.length - 1]}` : "Thinking…"}
        </p>
      )}
      {answer && (
        <AnswerText text={answer} renderSource={number => {
          const source = sources.find(s => s.number === number);
          return <SourceNumber number={number} source={source} onOpen={opener(source)} />;
        }} />
      )}
      {state === "stopped" && <p className="mb-0 text-xs text-muted-foreground">Stopped.</p>}
      {state === "failed" && <p className="mb-0 text-xs text-destructive" role="alert">{error}</p>}
      {cutOff && <p className="mb-0 text-xs text-muted-foreground">The answer was too long and ends here.</p>}
      {unsupported.length > 0 && (
        <p className="mb-0 flex gap-1.5 rounded border border-amber-300 bg-amber-50 p-2 text-xs text-amber-900">
          <TriangleAlert className="mt-0.5 h-3 w-3 shrink-0" aria-hidden />
          <span>{unsupported.join(", ")}: {unsupported.length === 1 ? "this number is" : "these numbers are"} in none of the sources. Don't rely on {unsupported.length === 1 ? "it" : "them"}.</span>
        </p>
      )}
      {state === "done" && fromPicture && <p className="mb-0 text-xs text-muted-foreground">Numbers read from a picture are only approximate.</p>}
      {sources.length > 0 && state !== "running" && (
        <div className="space-y-0.5">
          <div className="text-xs font-medium text-muted-foreground">Sources</div>
          <ol className="space-y-0.5">
            {sources.map(source => {
              const open = opener(source);
              return (
                <li key={source.number} className="flex items-baseline gap-1 text-xs">
                  <span className="w-4 shrink-0 text-right tabular-nums text-muted-foreground">{source.number}</span>
                  {open ? <button type="button" className="min-w-0 truncate text-left text-primary hover:underline" title={`Open: ${source.title}`} onClick={open}>{source.title}</button>
                    : <span className="min-w-0 truncate" title={source.title}>{source.title}</span>}
                </li>
              );
            })}
          </ol>
        </div>
      )}
      {state === "done" && (
        <Button size="sm" variant="ghost" className="h-6 px-1.5 text-xs text-muted-foreground" onClick={copy}>
          {isCopied ? <Check className="h-3 w-3" /> : <Copy className="h-3 w-3" />}{isCopied ? "Copied" : "Copy"}
        </Button>
      )}
    </div>
  );
};

/** Questions and answers next to everything else. Things are attached here, or with the Ask buttons all over the page. */
export const AssistantPanel = ({ view, onOpenView }: { view: AssistantView; onOpenView: (query: string) => void }) => {
  const { status, isOpen, focusRequest, close, attachments, attach, detach, exchanges, ask, stop, startOver } = useAssistant();
  const isNarrow = useIsNarrow();
  const [question, setQuestion] = useState("");
  const [isDragging, setIsDragging] = useState(false);
  const field = useRef<HTMLTextAreaElement>(null);
  const files = useRef<HTMLInputElement>(null);
  const list = useRef<HTMLDivElement>(null);
  const followsEnd = useRef(true);
  const last = exchanges[exchanges.length - 1];
  const isRunning = last?.state === "running";

  useEffect(() => { if (isOpen) field.current?.focus(); }, [isOpen, focusRequest]);
  // Stays at the end while an answer is written, unless the reader has scrolled up
  useEffect(() => {
    if (followsEnd.current && list.current) list.current.scrollTop = list.current.scrollHeight;
  }, [exchanges]);

  if (!isOpen || !status) return null;

  const add = async (chosen: Iterable<File>) => {
    for (const file of chosen) {
      try {
        attach(await fileAttachment(file));
      } catch (error) {
        toast.error(error instanceof Error ? error.message : "The file can't be read.");
      }
    }
  };
  const send = (text: string) => {
    if (!text.trim() || isRunning) return;
    followsEnd.current = true;
    ask(text.trim());
    setQuestion("");
  };
  const onSubmit = (event: FormEvent) => {
    event.preventDefault();
    send(question);
  };
  const onPaste = (event: ClipboardEvent) => {
    if (event.clipboardData.files.length === 0) return;
    event.preventDefault();
    void add([...event.clipboardData.files]);
  };
  const onDrop = (event: DragEvent) => {
    // Otherwise the page takes it for audio
    event.preventDefault();
    event.stopPropagation();
    setIsDragging(false);
    void add([...event.dataTransfer.files]);
  };

  return (
    <aside
      aria-label="Assistant"
      className="fixed inset-y-0 right-0 z-40 flex w-full flex-col border-l border-border bg-card shadow-lg sm:w-[25rem] min-[1500px]:static min-[1500px]:z-auto min-[1500px]:shrink-0 min-[1500px]:shadow-none"
      onKeyDown={event => { if (event.key === "Escape") close(); }}
      onDragEnter={event => { event.stopPropagation(); setIsDragging(true); }}
      onDragOver={event => { event.preventDefault(); event.stopPropagation(); }}
      onDragLeave={event => { event.stopPropagation(); if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setIsDragging(false); }}
      onDrop={onDrop}
    >
      <div className="flex items-center gap-2 border-b border-border bg-panel-header px-3 py-2">
        <h2 className="text-sm font-semibold">Assistant</h2>
        <HelpTip about="the assistant">
          <p>Ask about results, charts, clips, or how something works. The assistant looks things up in ECHO and shows its sources; click a number to see where it comes from.</p>
          <p>Attach what you want to talk about with the <b>Ask</b> buttons on the page, or add a picture, a table or a text file. You can paste screenshots.</p>
          <p>It can be wrong. Numbers are compared with the sources, and those that are in none of them are pointed out, but its explanations aren't checked. Numbers from pictures are only approximate.</p>
          <p>It runs on this server ({status.model}). Questions and attachments aren't sent to anyone else or stored; the conversation is gone when you close the page.</p>
        </HelpTip>
        <Button size="sm" variant="ghost" className="ml-auto h-7 px-2 text-xs" onClick={startOver} disabled={exchanges.length === 0 && attachments.length === 0}>
          <Plus className="h-3.5 w-3.5" />New
        </Button>
        <Button size="sm" variant="ghost" className="h-7 w-7 p-0" aria-label="Close the assistant" onClick={close}><X className="h-4 w-4" /></Button>
      </div>

      <div
        ref={list} role="log" aria-label="Conversation" className="min-h-0 flex-1 space-y-4 overflow-y-auto p-3"
        onScroll={({ currentTarget: e }) => { followsEnd.current = e.scrollHeight - e.scrollTop - e.clientHeight < 40; }}
      >
        {!status.ready && (
          <p className="mb-0 rounded border border-amber-300 bg-amber-50 p-2 text-xs text-amber-900" role="status">The assistant isn't running right now. Everything else in ECHO still works.</p>
        )}
        {exchanges.length === 0 && (
          <div className="space-y-2">
            <p className="mb-0 text-xs text-muted-foreground">
              {attachments.length > 0 ? "Ask something about what you attached." : "Ask about what is on screen, or attach something with the Ask buttons on the page."}
            </p>
            {suggestions(view, attachments.length > 0).map(text => (
              <button key={text} type="button" disabled={!status.ready} onClick={() => send(text)}
                className="block w-full rounded border border-border px-2.5 py-1.5 text-left text-xs hover:border-primary/50 hover:bg-muted/50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50">
                {text}
              </button>
            ))}
          </div>
        )}
        {exchanges.map(exchange => (
          <div key={exchange.id} className="space-y-2">
            <div className="ml-6 rounded-md bg-primary/10 px-2.5 py-1.5">
              <p className="mb-0 whitespace-pre-line break-words text-xs">{exchange.question}</p>
              {exchange.attached.length > 0 && <p className="mb-0 mt-1 truncate text-xs text-muted-foreground" title={exchange.attached.join("\n")}>With {exchange.attached.join(", ")}</p>}
            </div>
            <Answer exchange={exchange} onOpenView={query => {
              onOpenView(query);
              if (isNarrow) close(); // it would cover what was opened
            }} />
          </div>
        ))}
      </div>

      <form className="space-y-2 border-t border-border p-3" onSubmit={onSubmit}>
        {attachments.length > 0 && (
          <ul className="flex flex-wrap gap-1.5" aria-label="Attached">
            {attachments.map(({ id, name, kind }) => {
              const Icon = KIND_ICONS[kind];
              return (
                <li key={id} className="flex max-w-full items-center gap-1 rounded border border-border bg-muted/50 py-0.5 pl-1.5 text-xs">
                  <Icon className="h-3 w-3 shrink-0 text-muted-foreground" aria-hidden />
                  <span className="truncate" title={name}>{name}</span>
                  <button type="button" className="rounded p-1 text-muted-foreground hover:text-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring" aria-label={`Remove ${name}`} onClick={() => detach(id)}>
                    <X className="h-3 w-3" />
                  </button>
                </li>
              );
            })}
          </ul>
        )}
        <div className={`rounded-md border bg-background focus-within:ring-2 focus-within:ring-ring ${isDragging ? "border-primary" : "border-input"}`}>
          <Textarea
            ref={field} value={question} rows={2} maxLength={8000} aria-label="Your question"
            placeholder={isDragging ? "Drop it here" : "Ask a question"}
            className="min-h-0 resize-none border-0 px-2.5 py-2 text-xs focus-visible:ring-0 focus-visible:ring-offset-0"
            onChange={event => setQuestion(event.target.value)} onPaste={onPaste}
            onKeyDown={event => {
              if (event.key === "Enter" && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                send(question);
              }
            }}
          />
          <div className="flex items-center justify-between p-1.5">
            <input ref={files} type="file" multiple hidden accept={ACCEPTED_FILES} aria-label="Files to attach"
              onChange={event => { void add([...(event.target.files ?? [])]); event.target.value = ""; }} />
            <Button type="button" size="sm" variant="ghost" className="h-7 px-2 text-xs text-muted-foreground" title="Picture, table or text" onClick={() => files.current?.click()}>
              <Paperclip className="h-3.5 w-3.5" />Attach
            </Button>
            {isRunning
              ? <Button type="button" size="sm" variant="outline" className="h-7 text-xs" onClick={stop}><Square className="h-3 w-3" />Stop</Button>
              : <Button type="submit" size="sm" className="h-7 w-7 p-0" aria-label="Send" disabled={!question.trim() || !status.ready}><ArrowUp className="h-4 w-4" /></Button>}
          </div>
        </div>
        <p className="mb-0 text-xs text-muted-foreground">The assistant can be wrong. Check what matters.</p>
      </form>
    </aside>
  );
};
