import { useEffect, useLayoutEffect, useMemo, useState } from "react";
import * as Dialog from "@radix-ui/react-dialog";
import { Button } from "@/components/ui/button";
import { useAssistant } from "@/contexts/AssistantContext";
import { rememberTour } from "@/lib/tour";
import type { PanelId } from "@/components/layout/panels";

interface Step {
  /** Value of the data-tour attribute of what the step is about; none for a step in the middle of the screen */
  target?: string;
  /** Panel to open first on small screens, where only one shows at a time */
  panel?: PanelId;
  title: string;
  text: string;
}

// Only on servers that have one
const ASSISTANT: Step = { target: "assistant", title: "6. Ask", text: "Click here to chat with the assistant. It explains results, charts and clips, and shows where its numbers come from. To ask about a chart, click Ask next to it, or choose it in the chat." };
const STEPS: Step[] = [
  { title: "Welcome to ECHO", text: "ECHO shows what speech models do with audio, and why. This tour takes about a minute. You can open it again with the question mark at the top right." },
  { target: "model", title: "1. Choose a model and a dataset", text: "Whisper models write down what is said. Emotion models name the speaker's emotion. Every panel follows this choice." },
  { target: "files", panel: "files", title: "2. Pick a file", text: "The model works through the dataset by itself, and you can pause it. Click a file to look at it, or add your own with Upload, Record, or by dropping it anywhere." },
  { target: "details", panel: "details", title: "3. Listen, and check the prediction", text: "The selected clip, its prediction, and the right answer where the dataset has one." },
  { target: "analysis", panel: "analysis", title: "4. Find out why", text: "Timeline shows everything about the clip at once. The other tabs look closer: which sounds mattered, where the model looked, what noise does to it, how models compare, the results for the whole dataset, what each layer of the model knows, and who speaks." },
  { target: "embeddings", panel: "embeddings", title: "5. See the dataset from above", text: "Each point is a file; the model hears files that lie close together as alike. Draw a box around points to analyse them as a group." },
  { title: "Not sure what a chart means?", text: "Every chart has “How to read this” next to its title." },
];

const CARD = 340;
const MARGIN = 12;

/** Below, above or inside what is explained: wherever it fits. */
function cardPosition(box: DOMRect): React.CSSProperties {
  const left = Math.max(MARGIN, Math.min(window.innerWidth - CARD - MARGIN, box.left + box.width / 2 - CARD / 2));
  const room = 220;
  if (window.innerHeight - box.bottom > room) return { left, top: box.bottom + MARGIN };
  if (box.top > room) return { left, bottom: window.innerHeight - box.top + MARGIN };
  return { left, bottom: Math.max(MARGIN, window.innerHeight - box.bottom + MARGIN) };
}

interface TourProps {
  isOpen: boolean;
  onClose: () => void;
  onShowPanel: (panel: PanelId) => void;
}

/** Explains the parts of the screen one by one. */
export const Tour = ({ isOpen, onClose, onShowPanel }: TourProps) => {
  const [index, setIndex] = useState(0);
  const [box, setBox] = useState<DOMRect | null>(null);
  const hasAssistant = useAssistant().status !== null;
  const steps = useMemo(() => (hasAssistant ? [...STEPS.slice(0, -1), ASSISTANT, STEPS[STEPS.length - 1]] : STEPS), [hasAssistant]);
  const step = steps[index];
  const isLast = index === steps.length - 1;

  useEffect(() => { if (isOpen) setIndex(0); }, [isOpen]);

  useLayoutEffect(() => {
    if (!isOpen) return;
    if (step.panel) onShowPanel(step.panel);
    const measure = () => setBox(step.target ? document.querySelector(`[data-tour="${step.target}"]`)?.getBoundingClientRect() ?? null : null);
    // The panel may only appear now
    const frame = requestAnimationFrame(measure);
    window.addEventListener("resize", measure);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("resize", measure);
    };
  }, [isOpen, step, onShowPanel]);

  const close = () => {
    rememberTour();
    onClose();
  };

  return (
    <Dialog.Root open={isOpen} onOpenChange={open => { if (!open) close(); }}>
      <Dialog.Portal>
        <Dialog.Overlay className={`fixed inset-0 z-50 ${box ? "" : "bg-black/50"}`} />
        {box && (
          <div
            aria-hidden
            className="pointer-events-none fixed z-50 rounded-md border-2 border-primary transition-all"
            // The shadow darkens everything but what is explained
            style={{ left: box.left - 2, top: box.top - 2, width: box.width + 4, height: box.height + 4, boxShadow: "0 0 0 200vmax rgb(0 0 0 / 0.5)" }}
          />
        )}
        <Dialog.Content
          // Above the frame, which comes later in the page once there is something to explain
          className={`fixed z-[60] max-w-[calc(100vw-24px)] space-y-3 rounded-md border border-border bg-popover p-4 text-popover-foreground shadow-lg outline-none ${box ? "" : "left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2"}`}
          style={{ width: CARD, ...(box ? cardPosition(box) : {}) }}
          onInteractOutside={event => event.preventDefault()}
        >
          <Dialog.Title className="text-base font-semibold">{step.title}</Dialog.Title>
          <Dialog.Description className="mb-0 text-sm" aria-live="polite">{step.text}</Dialog.Description>
          <div className="flex items-center gap-2">
            <span className="mr-auto text-xs text-muted-foreground">{index + 1} of {steps.length}</span>
            {!isLast && <Button size="sm" variant="ghost" onClick={close}>Skip</Button>}
            {index > 0 && <Button size="sm" variant="outline" onClick={() => setIndex(index - 1)}>Back</Button>}
            <Button size="sm" onClick={() => (isLast ? close() : setIndex(index + 1))}>{isLast ? "Done" : "Next"}</Button>
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
};
