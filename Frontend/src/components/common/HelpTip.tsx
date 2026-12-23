import type { ReactNode } from "react";
import { HelpCircle } from "lucide-react";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";

interface HelpTipProps {
  /** What the explanation is about, e.g. "the model" */
  about: string;
  /** Text next to the icon; without it only the icon shows */
  label?: string;
  children: ReactNode;
}

/** An explanation behind a question mark. It opens on click, so it also works by touch and keyboard. */
export const HelpTip = ({ about, label, children }: HelpTipProps) => (
  <Popover>
    <PopoverTrigger asChild>
      <button
        type="button"
        aria-label={label ? `${label}: ${about}` : `About ${about}`}
        className="inline-flex shrink-0 items-center gap-1 rounded p-0.5 text-xs font-normal text-muted-foreground hover:text-primary focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring print:hidden"
      >
        <HelpCircle className="h-3.5 w-3.5" aria-hidden />
        {label}
      </button>
    </PopoverTrigger>
    <PopoverContent align="start" collisionPadding={8} className="w-80 max-w-[calc(100vw-1rem)] space-y-2 p-3 text-xs font-normal leading-relaxed [&_p]:mb-0 [&_p]:text-xs">
      {children}
    </PopoverContent>
  </Popover>
);

/** Every chart has one, always under the same name. */
export const HowToRead = ({ chart, children }: { chart: string; children: ReactNode }) => (
  <HelpTip about={chart} label="How to read this">{children}</HelpTip>
);
