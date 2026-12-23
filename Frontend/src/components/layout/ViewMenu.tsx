import { useState } from "react";
import { Bookmark, Link, Trash2 } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Popover, PopoverContent, PopoverTrigger } from "@/components/ui/popover";
import { deleteView, savedViews, saveView } from "@/lib/view";

interface ViewMenuProps {
  /** Query string of what is on screen */
  query: string;
  /** Something on screen that a link can't show to others, if any */
  note?: string;
  onOpenView: (query: string) => void;
}

/** Links to what is on screen, and views kept in this browser. */
export const ViewMenu = ({ query, note, onOpenView }: ViewMenuProps) => {
  const [isOpen, setIsOpen] = useState(false);
  const [views, setViews] = useState(savedViews);
  const [name, setName] = useState("");
  const link = `${window.location.origin}/${query}`;

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(link);
      toast.success("Link copied");
    } catch {
      // Not allowed on pages without https; the link can still be selected by hand
      toast.error("The browser did not allow copying. Select the link and copy it yourself.");
    }
  };
  const store = (change: () => typeof views) => {
    try {
      setViews(change());
    } catch {
      toast.error("The browser did not allow saving.");
    }
  };

  return (
    <Popover open={isOpen} onOpenChange={open => { setIsOpen(open); if (open) setViews(savedViews()); }}>
      <PopoverTrigger asChild>
        <Button variant="outline" size="sm" className="h-7 text-xs"><Bookmark className="h-3.5 w-3.5 mr-1.5" />Views</Button>
      </PopoverTrigger>
      <PopoverContent align="end" className="w-80 space-y-4 text-xs">
        <div className="space-y-1.5">
          <div className="font-medium">Share this view</div>
          <div className="flex gap-1.5">
            <Input readOnly value={link} aria-label="Link to this view" className="h-7 text-xs" onFocus={event => event.target.select()} />
            <Button size="sm" variant="outline" className="h-7 text-xs shrink-0" onClick={copy}><Link className="h-3 w-3 mr-1" />Copy</Button>
          </div>
          {note && <p className="text-muted-foreground">{note}</p>}
        </div>
        <form className="space-y-1.5" onSubmit={event => {
          event.preventDefault();
          if (!name.trim()) return;
          store(() => saveView({ name: name.trim(), query }));
          setName("");
        }}>
          <div className="font-medium">Save it in this browser</div>
          <div className="flex gap-1.5">
            <Input value={name} onChange={event => setName(event.target.value)} placeholder="Name" aria-label="Name of the view" className="h-7 text-xs" />
            <Button size="sm" type="submit" className="h-7 text-xs shrink-0" disabled={!name.trim()}>Save</Button>
          </div>
        </form>
        {views.length > 0 && (
          <ul className="max-h-48 overflow-auto" aria-label="Saved views">
            {views.map(view => (
              <li key={view.name} className="flex items-center justify-between gap-2 border-t border-border py-1">
                <button className="text-left text-primary hover:underline truncate" onClick={() => { onOpenView(view.query); setIsOpen(false); }}>{view.name}</button>
                <Button size="sm" variant="ghost" className="h-6 w-6 p-0 shrink-0" aria-label={`Delete ${view.name}`} onClick={() => store(() => deleteView(view.name))}>
                  <Trash2 className="h-3 w-3" />
                </Button>
              </li>
            ))}
          </ul>
        )}
      </PopoverContent>
    </Popover>
  );
};
