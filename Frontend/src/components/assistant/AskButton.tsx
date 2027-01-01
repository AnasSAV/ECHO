import { useEffect, useId, useRef } from "react";
import { MessageCircleQuestion } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { useAssistant } from "@/contexts/AssistantContext";
import { originOf, type Attachment } from "@/lib/assistant";

interface AskButtonProps {
  /** Name of the chart or result, as people see it on the page */
  title: string;
  /** What to attach, made when it is chosen. Null if there is nothing yet. */
  attachment: () => Attachment | null;
  className?: string;
}

/**
 * Hands a chart or result to the assistant. While the button is on the page, the assistant's own window offers the same.
 * Shows only on servers that have an assistant.
 */
export const AskButton = ({ title, attachment, className = "" }: AskButtonProps) => {
  const { status, view, attach, offer } = useAssistant();
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);
  const add = () => {
    try {
      const made = attachment();
      if (made) attach(made.kind === "result" ? made : { ...made, note: originOf(view) });
    } catch (error) {
      toast.error(`Could not attach it: ${error instanceof Error ? error.message : error}`);
    }
  };
  const latest = useRef({ title, add });
  latest.current = { title, add };
  const isShown = status !== null;
  useEffect(() => (isShown ? offer(id, { get title() { return latest.current.title; }, add: () => latest.current.add(), element: button.current! }) : undefined),
    [offer, id, isShown]);

  if (!isShown) return null;
  return (
    <Button
      ref={button} type="button" size="sm" variant="ghost" className={`h-6 shrink-0 px-2 text-xs text-muted-foreground print:hidden ${className}`}
      aria-label={`Ask about ${title}`} title={`Ask the assistant about ${title}`} onClick={add}
    >
      <MessageCircleQuestion className="h-3 w-3" />Ask
    </Button>
  );
};
