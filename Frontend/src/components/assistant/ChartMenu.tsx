import { useState } from "react";
import { ChartNoAxesColumn } from "lucide-react";
import { Button } from "@/components/ui/button";
import {
  DropdownMenu, DropdownMenuContent, DropdownMenuGroup, DropdownMenuItem, DropdownMenuLabel, DropdownMenuSeparator, DropdownMenuTrigger,
} from "@/components/ui/dropdown-menu";
import { useAssistant, type Offer } from "@/contexts/AssistantContext";
import { resultsElsewhere, type AssistantView } from "@/lib/assistant";

/** Everything that can be asked about: what is on the page now, and what other tabs have for the same model, dataset and clip. */
export const ChartMenu = ({ view }: { view: AssistantView }) => {
  const { attach, offers } = useAssistant();
  const [shown, setShown] = useState<Offer[]>([]);
  const elsewhere = resultsElsewhere(view);
  return (
    <DropdownMenu onOpenChange={isOpen => { if (isOpen) setShown(offers()); }}>
      <DropdownMenuTrigger asChild>
        <Button type="button" size="sm" variant="ghost" className="h-7 px-2 text-xs text-muted-foreground">
          <ChartNoAxesColumn className="h-3.5 w-3.5" />Add a chart or result
        </Button>
      </DropdownMenuTrigger>
      {/* The question field gets the focus when something is added, and not the button again */}
      <DropdownMenuContent align="start" side="top" collisionPadding={8} className="max-h-[min(24rem,var(--radix-dropdown-menu-content-available-height))] w-80 max-w-[calc(100vw-1rem)] overflow-y-auto"
        onCloseAutoFocus={event => event.preventDefault()} onKeyDown={event => { if (event.key === "Escape") event.stopPropagation(); }}>
        {shown.length > 0 && (
          <DropdownMenuGroup>
            <DropdownMenuLabel className="text-xs text-muted-foreground">On the page now</DropdownMenuLabel>
            {shown.map((offer, i) => <DropdownMenuItem key={i} className="text-xs" onSelect={offer.add}>{offer.title}</DropdownMenuItem>)}
          </DropdownMenuGroup>
        )}
        {shown.length > 0 && elsewhere.length > 0 && <DropdownMenuSeparator />}
        {elsewhere.length > 0 && (
          <DropdownMenuGroup>
            <DropdownMenuLabel className="text-xs text-muted-foreground">In other tabs</DropdownMenuLabel>
            {elsewhere.map(result => <DropdownMenuItem key={result.name} className="text-xs" onSelect={() => attach(result)}><span className="min-w-0 break-words">{result.name}</span></DropdownMenuItem>)}
          </DropdownMenuGroup>
        )}
        {shown.length + elsewhere.length === 0 && <p className="mb-0 p-2 text-xs text-muted-foreground">Choose a dataset or a clip first.</p>}
      </DropdownMenuContent>
    </DropdownMenu>
  );
};
