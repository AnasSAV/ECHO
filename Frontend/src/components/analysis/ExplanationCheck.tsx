import { useEffect, useRef, useState } from "react";
import { FlaskConical } from "lucide-react";
import { Button } from "@/components/ui/button";
import { JobStatus } from "@/components/common/JobStatus";
import { LineChart } from "@/components/charts/LineChart";
import { TranscriptDiff } from "@/components/predictions/TranscriptDiff";
import { postJson } from "@/lib/api";
import type { AudioReference } from "@/lib/audioFiles";
import { useChartColors } from "@/lib/chartColors";
import { percent } from "@/lib/evaluation";
import { isTranscription } from "@/lib/models";
import { diffWords } from "@/lib/wordDiff";

/** POST /saliency/check */
export interface ExplanationCheckResult {
  /** Shares of the clip that were silenced */
  removed: number[];
  important: number[];
  random: number[];
  random_low: number[];
  random_high: number[];
  shown_at: number;
  important_drop: number;
  random_drop: number;
  verdict: "holds" | "weak" | "fails" | "unclear";
  target: string;
  before: string;
  after: string;
}

interface ExplanationCheckProps {
  model: string;
  method: string;
  wordIndex: number | null;
  reference: AudioReference;
}

const VERDICTS: Record<ExplanationCheckResult["verdict"], { title: string; text: string; className: string }> = {
  holds: { title: "The explanation holds", text: "Silencing the parts it calls important hurts clearly more than silencing random parts.", className: "border-green-300 bg-green-50 text-green-900" },
  weak: { title: "The explanation is weak", text: "Silencing the parts it calls important hurts only a little more than silencing random parts.", className: "border-amber-300 bg-amber-50 text-amber-900" },
  fails: { title: "The explanation does not hold", text: "Silencing random parts hurts at least as much as silencing the parts it calls important. Try another method.", className: "border-red-300 bg-red-50 text-red-900" },
  unclear: { title: "No clear answer", text: "The output hardly changes, whatever is silenced, so this clip can't tell a good explanation from a bad one.", className: "border-border bg-muted text-foreground" },
};

/** Tests an explanation: does the output suffer when the parts it calls important are silenced? */
export const ExplanationCheck = ({ model, method, wordIndex, reference }: ExplanationCheckProps) => {
  const [result, setResult] = useState<ExplanationCheckResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);

  const run = async () => {
    controller.current?.abort();
    const { signal } = (controller.current = new AbortController());
    setIsRunning(true);
    setError(null);
    try {
      const data = await postJson<ExplanationCheckResult>(
        "/saliency/check", { model, method, word_index: wordIndex ?? undefined, ...reference }, signal);
      if (!signal.aborted) setResult(data);
    } catch (err) {
      if (signal.aborted) return;
      console.error("The explanation check failed:", err);
      setError(err instanceof Error ? err.message : "Unknown error");
    } finally {
      if (!signal.aborted) setIsRunning(false);
    }
  };

  const { series } = useChartColors();
  const verdict = result && VERDICTS[result.verdict];
  return (
    <div className="border-t border-border pt-3 space-y-3">
      <div className="flex items-center justify-between gap-3">
        <p className="text-xs text-muted-foreground">
          <span className="font-medium text-foreground">Can you trust this explanation?</span>{" "}
          Silence what it calls important and see whether the prediction suffers.
        </p>
        <Button size="sm" variant="outline" className="h-7 text-xs shrink-0" disabled={isRunning} onClick={run}>
          <FlaskConical className="h-3 w-3" />
          {result ? "Check again" : "Check"}
        </Button>
      </div>
      {isRunning && <JobStatus label="Silencing parts of the clip and predicting each version" onCancel={() => { controller.current?.abort(); setIsRunning(false); }} />}
      {error && <p className="text-xs text-destructive">{error}</p>}
      {result && verdict && (
        <>
          <div className={`rounded border p-2 text-xs ${verdict.className}`} role="status">
            <span className="font-semibold">{verdict.title}.</span> {verdict.text}{" "}
            Average loss of probability: {percent(result.important_drop)} against {percent(result.random_drop)} at random.
          </div>
          <LineChart
            title={`Probability of ${result.target} as audio is silenced`}
            filename={`explanation_check_${model}_${method}`}
            points={result.removed.map(share => percent(share, 0))}
            xLabel="Share of the clip silenced"
            yLabel="Probability"
            yMax={1}
            format={value => percent(value, 0)}
            help={
              <>
                <p>From left to right, more and more of the clip is silenced. The height is how sure the model still is of its original answer.</p>
                <p>The solid line silences what the explanation calls important first. If the explanation is right, it falls much faster than the dashed line, which silences at random.</p>
              </>
            }
            series={[
              { name: "Most important first", color: series[0], values: result.important },
              { name: "In random order (band: lowest to highest of 10)", color: series[1], values: result.random, range: [result.random_low, result.random_high], dashed: true },
            ]}
          />
          <div className="text-xs space-y-1">
            <div className="font-medium">Prediction without the most important {percent(result.shown_at, 0)} of the clip</div>
            {isTranscription(model)
              ? <TranscriptDiff steps={diffWords(result.before, result.after)} referenceName="before" predictedName="after" />
              : result.before === result.after
                ? <p className="text-xs">Still <b>{result.after}</b>.</p>
                : <p className="text-xs">Changes from <b>{result.before}</b> to <b>{result.after}</b>.</p>}
          </div>
        </>
      )}
    </div>
  );
};
