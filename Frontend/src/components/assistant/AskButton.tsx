import { MessageCircleQuestion } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { useAssistant } from "@/contexts/AssistantContext";
import { originOf, type Attachment } from "@/lib/assistant";

interface AskButtonProps {
  /** Completes "Ask about …" */
  about: string;
  /** What to attach, made when the button is clicked. Null if there is nothing yet. */
  attachment: () => Attachment | null | Promise<Attachment>;
  className?: string;
}

/** Hands what is on screen to the assistant. Shows only on servers that have one. */
export const AskButton = ({ about, attachment, className = "" }: AskButtonProps) => {
  const { status, view, attach } = useAssistant();
  if (!status) return null;
  return (
    <Button
      size="sm" variant="ghost" className={`h-6 shrink-0 px-2 text-xs text-muted-foreground print:hidden ${className}`}
      aria-label={`Ask about ${about}`} title={`Ask the assistant about ${about}`}
      onClick={async () => {
        try {
          const made = await attachment();
          if (made) attach(made.kind === "result" ? made : { ...made, note: originOf(view) });
        } catch (error) {
          toast.error(`Could not attach it: ${error instanceof Error ? error.message : error}`);
        }
      }}
    >
      <MessageCircleQuestion className="h-3 w-3" />Ask
    </Button>
  );
};
