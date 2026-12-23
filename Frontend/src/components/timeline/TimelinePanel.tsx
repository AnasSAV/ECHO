import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { JobStatus } from "@/components/common/JobStatus";
import { LayerHeadSelect } from "@/components/visualization/LayerHeadSelect";
import { useAttention } from "@/hooks/useAttention";
import { useSaliency } from "@/hooks/useSaliency";
import { useSamples } from "@/hooks/useSamples";
import type { SpokenWord } from "@/hooks/useWords";
import type { HeadChoice } from "@/lib/attention";
import { audioReference, audioUrl, type AudioSelection } from "@/lib/audioFiles";
import { SAMPLE_RATE } from "@/lib/audioSamples";
import { isTranscription } from "@/lib/models";
import { methodFor, saliencyMethods } from "@/lib/saliency";
import { attentionSpans, saliencySpans } from "@/lib/timeline";
import { ClipTimeline } from "./ClipTimeline";

interface TimelinePanelProps {
  selection: AudioSelection;
  model: string;
  dataset: string;
  words: SpokenWord[] | null;
  wordIndex: number | null;
  onWordChange: (index: number | null) => void;
  /** Shared with the Saliency and Attention tabs */
  method: string | null;
  onMethodChange: (method: string) => void;
  head: HeadChoice;
  onHeadChange: (head: HeadChoice) => void;
  onPlay: (start: number, end: number) => void;
}

/** The selected clip with everything the model tells about it, lined up in time. */
export const TimelinePanel = ({
  selection, model, dataset, words, wordIndex, onWordChange, method: chosenMethod, onMethodChange, head, onHeadChange, onPlay,
}: TimelinePanelProps) => {
  const method = methodFor(model, chosenMethod);
  const saliency = useSaliency(selection, model, dataset, method.id, wordIndex);
  const attention = useAttention(selection, model, dataset, head);
  const { samples, failed } = useSamples(audioUrl(selection, dataset));
  const duration = samples ? samples.length / SAMPLE_RATE : saliency.data?.total_duration ?? attention.data?.total_duration;
  const name = typeof selection === "string" ? selection : selection?.filename;

  if (!audioReference(selection, dataset)) {
    return <Card><CardContent className="p-8 text-center text-xs text-muted-foreground">Select an audio file to see its timeline.</CardContent></Card>;
  }

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Timeline</CardTitle>
        <p className="text-xs text-muted-foreground mb-0">What is heard, what is written, what mattered and where the model looked, moment by moment.</p>
      </CardHeader>
      <CardContent className="space-y-4">
        {saliency.isLoading && <JobStatus key={`${name} ${method.id} ${wordIndex}`} label={`Computing saliency with ${method.name}`} onCancel={saliency.cancel} />}
        {[failed && "The audio can't be shown: the browser could not read it.", saliency.error, attention.error]
          .filter((message, i, all) => message && all.indexOf(message) === i)
          .map(message => <p key={String(message)} className="text-xs text-destructive mb-0" role="alert">{message}</p>)}
        {duration ? (
          <ClipTimeline
            filename={`timeline_${model}_${name}`}
            duration={duration}
            samples={samples}
            words={words}
            hasWords={isTranscription(model)}
            wordIndex={wordIndex}
            onWordChange={onWordChange}
            saliency={{
              spans: saliency.data && saliencySpans(saliency.data),
              analysed: saliency.data?.analysed_duration ?? duration,
              note: saliency.error ? "Not available" : saliency.wasCancelled ? "Cancelled. Choose a method to compute it." : "Computing…",
            }}
            attention={{
              spans: attention.data && attentionSpans(attention.data),
              analysed: attention.data?.analysed_duration ?? duration,
              note: attention.error ? "Not available" : "Computing…",
            }}
            onPlay={onPlay}
          />
        ) : !failed && <p className="py-8 text-center text-xs text-muted-foreground">Reading the audio…</p>}
        <div className="flex flex-wrap items-end gap-4">
          <div className="w-44">
            <span className="text-xs font-medium">Saliency method</span>
            <Select value={method.id} onValueChange={onMethodChange}>
              <SelectTrigger className="h-8 text-xs" aria-label="Saliency method"><SelectValue /></SelectTrigger>
              <SelectContent>
                {saliencyMethods(model).map(({ id, name }) => <SelectItem key={id} value={id}>{name}</SelectItem>)}
              </SelectContent>
            </Select>
          </div>
          {attention.size && (
            <div className="w-64">
              <LayerHeadSelect {...attention.size} layer={head.layer ?? attention.size.layer} head={head.head}
                onLayerChange={layer => onHeadChange({ ...head, layer })} onHeadChange={next => onHeadChange({ ...head, head: next })} />
            </div>
          )}
        </div>
        {saliency.data && (
          <p className="text-xs text-muted-foreground mb-0">
            Saliency explains {saliency.data.target}. Attention is that of layer {attention.data?.layer ?? "…"}, head {head.head}; other heads look elsewhere.
          </p>
        )}
      </CardContent>
    </Card>
  );
};
