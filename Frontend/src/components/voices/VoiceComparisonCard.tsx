import { useEffect, useState } from "react";
import { AskButton } from "@/components/assistant/AskButton";
import { HowToRead } from "@/components/common/HelpTip";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { postJson } from "@/lib/api";
import { resultAttachment } from "@/lib/assistant";
import type { AudioSelection } from "@/lib/audioFiles";
import { clipOf, likelihood, SHORT_SECONDS, VERDICTS, type Clip, type VoiceComparison } from "@/lib/voices";

type Pair = [Clip | null, Clip | null];

// The chosen clips outlive the panel, which is gone while another tab is open
let remembered: Pair = [null, null];

const PLACES = ["First clip", "Second clip"] as const;

const Answer = ({ probability, verdict, seconds }: VoiceComparison) => {
  const shorter = Math.min(...seconds);
  return (
    <div className="space-y-2" role="status">
      <p className="text-sm font-semibold">{VERDICTS[verdict]}</p>
      <div className="max-w-md space-y-1">
        <div className="relative h-3 rounded bg-muted" aria-hidden>
          <div className="absolute inset-y-0 left-[10%] w-px bg-muted-foreground/60" />
          <div className="absolute inset-y-0 left-[90%] w-px bg-muted-foreground/60" />
          <div className="absolute top-1/2 h-4 w-4 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary ring-2 ring-card" style={{ left: `${2 + probability * 96}%` }} />
        </div>
        <div className="flex justify-between text-xs text-muted-foreground" aria-hidden><span>Different people</span><span>Same person</span></div>
      </div>
      <p className="text-xs">
        The chance that it is the same person is {likelihood(probability)}, if nothing else is known about the two clips.
        {verdict === "unclear" && shorter < SHORT_SECONDS && ` One clip has only ${shorter.toFixed(1)} s of speech; longer clips would tell more.`}
      </p>
    </div>
  );
};

/** Two clips next to each other: do they have the same speaker? */
export const VoiceComparisonCard = ({ selection, dataset }: { selection: AudioSelection; dataset: string }) => {
  const [pair, setPair] = useState<Pair>(remembered);
  const [result, setResult] = useState<VoiceComparison | null>(null);
  const [error, setError] = useState<string | null>(null);
  const selected = clipOf(selection, dataset);
  const [first, second] = pair;

  useEffect(() => {
    remembered = pair;
    setResult(null);
    setError(null);
    const [a, b] = pair;
    if (!a || !b) return;
    const controller = new AbortController();
    postJson("/voices/compare", { first: a.reference, second: b.reference }, controller.signal)
      .then(setResult)
      .catch(err => { if (!controller.signal.aborted) setError(err instanceof Error ? err.message : "Unknown error"); });
    return () => controller.abort();
  }, [pair]);

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Same person or not?</CardTitle>
        <p className="text-xs text-muted-foreground">Select a clip, make it the first one, then select another and make it the second.</p>
      </CardHeader>
      <CardContent className="space-y-3 text-xs">
        <div className="grid gap-2 md:grid-cols-2">
          {PLACES.map((place, i) => (
            <div key={place} className="flex items-center gap-2 rounded border border-border p-2">
              <div className="min-w-0 flex-1">
                <div className="text-muted-foreground">{place}</div>
                <div className="truncate font-mono" title={pair[i]?.name}>{pair[i]?.name ?? "–"}</div>
              </div>
              <Button size="sm" variant="outline" className="h-7 shrink-0 text-xs" disabled={!selected}
                aria-label={`Use selected clip as the ${place.toLowerCase()}`}
                onClick={() => setPair(before => (i === 0 ? [selected, before[1]] : [before[0], selected]))}>
                Use selected
              </Button>
            </div>
          ))}
        </div>
        {error && <p className="text-xs text-destructive" role="alert">{error}</p>}
        {result && <Answer {...result} />}
        {result && first && second && (
          <AskButton title="Same person or not?" attachment={() => {
            const uploads: Record<string, string> = {};
            const args = Object.fromEntries((["first", "second"] as const).flatMap((place, i) => {
              const { name, reference } = [first, second][i];
              if ("dataset" in reference) return [[`${place}_file`, reference.dataset_file], [`${place}_dataset`, reference.dataset]];
              uploads[name] = reference.file_path;
              return [[`${place}_file`, name]];
            }));
            return resultAttachment(`Voices of ${first.name} and ${second.name}`, "compare_voices", args, uploads);
          }} />
        )}
        {first && second && !result && !error && <p className="text-xs text-muted-foreground" role="status">Listening to the two voices…</p>}
        <HowToRead chart="Same person or not">
          <p>A model that was trained on the voices of 5,994 people turns each clip into numbers that describe the voice. The more alike these are, the more likely it is the same person. It listens to the voice, not to the words, and was tested in six languages.</p>
          <p>Between 10% and 90%, the two lines on the scale, ECHO doesn't decide. In tests on recordings of 12 datasets it was wrong in 2 to 4 of 100 cases when it did decide.</p>
          <p>Short clips, strong emotions, noise and another microphone make one person sound like two. People who resemble each other, such as siblings, can sound like one. It is no proof of who someone is.</p>
          <p>Voices of your own recordings are only held in memory, for an hour, and never stored. Compare only recordings of people who agree to it.</p>
        </HowToRead>
      </CardContent>
    </Card>
  );
};
