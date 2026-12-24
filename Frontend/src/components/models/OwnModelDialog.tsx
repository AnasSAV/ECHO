import { useState, type FormEvent } from "react";
import { AlertCircle, Box, Trash2 } from "lucide-react";
import { JobStatus } from "@/components/common/JobStatus";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { useOwnModel } from "@/hooks/useOwnModel";
import type { Schema } from "@/lib/api";

const LAST_SOURCE = "echo.ownModel";
const megabytes = (bytes: number) => Math.round(bytes / 1024 ** 2);

interface OwnModelDialogProps {
  /** The model in use */
  model: string;
  onReady: (id: string) => void;
  /** The model in use was removed */
  onRemoved: () => void;
}

const Current = ({ own, idleMinutes, isInUse, onUse, onRemove }: {
  own: Schema["OwnModelStatus"]; idleMinutes: number; isInUse: boolean; onUse: () => void; onRemove: () => void;
}) => {
  if (own.state === "loading") {
    const isDownloaded = own.done_bytes >= own.total_bytes;
    return isDownloaded
      ? <JobStatus key="load" label={`Loading ${own.label} into memory`} onCancel={onRemove} />
      : <JobStatus key="download" label={`Downloading ${own.label}, in MB`} done={megabytes(own.done_bytes)} total={megabytes(own.total_bytes)} onCancel={onRemove} />;
  }
  return (
    <section aria-label="Your model" className="space-y-2 rounded border border-border bg-muted/40 p-3 text-xs">
      <div className="flex items-start gap-2">
        <div className="min-w-0 flex-1">
          <h3 className="break-words text-sm font-semibold">{own.label}</h3>
          <p className="break-words text-muted-foreground">
            <a className="underline" href={`https://huggingface.co/${own.source}/tree/${own.revision}`} target="_blank" rel="noreferrer">{own.source}</a>
            {own.task === "transcription" ? ", writes down what is said" : ", names the emotion"}
          </p>
        </div>
        {own.state !== "failed" && <Button size="sm" disabled={isInUse} onClick={onUse}>{isInUse ? "In use" : "Use it"}</Button>}
        <Button size="sm" variant="outline" aria-label={`Remove ${own.label}`} onClick={onRemove}><Trash2 />Remove</Button>
      </div>
      {own.labels && <p>It chooses between: {own.labels.join(", ")}</p>}
      {own.state === "asleep" && (
        <p>Nobody used it for {idleMinutes} minutes, so it left the server's memory. It is downloaded again as soon as you use it.</p>
      )}
      {own.state === "failed" && <p role="alert" className="text-destructive">{own.error}</p>}
    </section>
  );
};

/** Lets users work with a model from Hugging Face, which the server doesn't keep. */
export const OwnModelDialog = ({ model, onReady, onRemoved }: OwnModelDialogProps) => {
  const [isOpen, setIsOpen] = useState(false);
  const [source, setSource] = useState(() => localStorage.getItem(LAST_SOURCE) ?? "");
  const [token, setToken] = useState("");
  const { offered, maxMb, idleMinutes, own, error, isAdding, add, remove } = useOwnModel(id => {
    setIsOpen(false);
    onReady(id);
  });
  if (!offered) return null;

  const isLoading = own?.state === "loading";
  const submit = async (event: FormEvent) => {
    event.preventDefault();
    const before = own?.id;
    if (await add(source.trim(), token.trim())) {
      // The new one takes a while, and the old one is gone already
      if (before === model) onRemoved();
      localStorage.setItem(LAST_SOURCE, source.trim());
      setSource("");
      setToken("");
    }
  };
  const letGo = async () => {
    // First, so that nothing waits for a model that is gone
    if (own?.id === model) onRemoved();
    await remove();
  };
  const progress = own && own.total_bytes > 0 ? Math.floor((own.done_bytes / own.total_bytes) * 100) : 0;

  return (
    <Dialog open={isOpen} onOpenChange={setIsOpen}>
      <DialogTrigger asChild>
        <Button size="sm" variant="outline">
          <Box className="h-4 w-4 mr-2" />{isLoading ? `Loading model ${progress}%` : "Own model"}
        </Button>
      </DialogTrigger>
      <DialogContent className="max-h-[90vh] max-w-lg overflow-y-auto">
        <DialogHeader>
          <DialogTitle>Your own model</DialogTitle>
          <DialogDescription>
            Use a model from Hugging Face. This server loads it into its memory and doesn't store it. Only you can use it, and it is gone when your session ends.
          </DialogDescription>
        </DialogHeader>

        {own && (
          <Current
            own={own} idleMinutes={idleMinutes} isInUse={own.id === model} onRemove={letGo}
            onUse={() => { setIsOpen(false); onReady(own.id); }}
          />
        )}

        {!isLoading && (
          <form onSubmit={submit} className="space-y-3 text-xs">
            <div className="space-y-1">
              <Label htmlFor="own-model-source" className="text-xs">{own ? "Another model" : "Model"}</Label>
              <Input
                id="own-model-source" value={source} onChange={event => setSource(event.target.value)} required
                placeholder="owner/name or link" autoComplete="off" spellCheck={false} aria-describedby="own-model-kinds"
              />
              <p id="own-model-kinds" className="text-muted-foreground">
                Whisper models, and emotion models based on Wav2Vec2, HuBERT or WavLM. The weights must be in the safetensors format, up to {Number((maxMb / 1024).toFixed(1))} GB.
              </p>
            </div>
            <div className="space-y-1">
              <Label htmlFor="own-model-token" className="text-xs">Token, only for a private model</Label>
              <Input
                id="own-model-token" type="password" value={token} onChange={event => setToken(event.target.value)}
                placeholder="hf_…" autoComplete="off" aria-describedby="own-model-token-note"
              />
              <p id="own-model-token-note" className="text-muted-foreground">
                <a className="underline" href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">Make one</a> that can only read this model. It is kept in memory as long as the model is here, and never stored.
              </p>
            </div>
            {error && <p role="alert" className="flex gap-1.5 text-destructive"><AlertCircle className="mt-0.5 h-3.5 w-3.5 shrink-0" aria-hidden />{error}</p>}
            {own && own.state !== "failed" && source.trim() && !source.includes(own.source) && <p>It takes the place of {own.label}, whose results are deleted.</p>}
            <Button type="submit" size="sm" disabled={isAdding || !source.trim()}>{isAdding ? "Looking it up…" : "Add model"}</Button>
          </form>
        )}
      </DialogContent>
    </Dialog>
  );
};
