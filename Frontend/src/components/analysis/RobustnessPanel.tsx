import { useEffect, useMemo, useRef, useState } from "react";
import { AskButton } from "@/components/assistant/AskButton";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { JobStatus } from "@/components/common/JobStatus";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { LineChart, type Series } from "@/components/charts/LineChart";
import { postJson } from "@/lib/api";
import { clipArguments, resultAttachment } from "@/lib/assistant";
import type { AudioReference } from "@/lib/audioFiles";
import { audioReference, type AudioSelection } from "@/lib/audioFiles";
import { rowFilename, type DatasetRow } from "@/lib/datasetRows";
import { useChartColors } from "@/lib/chartColors";
import { percent } from "@/lib/evaluation";
import { isTranscription, modelLabel } from "@/lib/models";
import { averageRobustness, type RobustnessResult } from "@/lib/robustness";

type Kind = "noise" | "pitch" | "speed";

const KINDS: Record<Kind, { label: string; xLabel: string; level: (value: number | null) => string }> = {
  noise: { label: "Noise", xLabel: "Loudness of the clip over the noise (less is noisier)", level: v => (v === null ? "no noise" : `${v} dB`) },
  pitch: { label: "Pitch", xLabel: "Pitch change (semitones)", level: v => (v === null ? "0" : `${v > 0 ? "+" : ""}${v}`) },
  speed: { label: "Speed", xLabel: "Speed", level: v => `${v ?? 1}×` },
};
const SAMPLE = 12;

interface RobustnessPanelProps {
  selectedFile: AudioSelection;
  model: string;
  dataset: string;
  rows: DatasetRow[];
}

/** How the prediction holds up as the audio changes step by step: for one file, or for a sample of the dataset. */
export const RobustnessPanel = ({ selectedFile, model, dataset, rows }: RobustnessPanelProps) => {
  const colors = useChartColors();
  const [kind, setKind] = useState<Kind>("noise");
  const [scope, setScope] = useState<"file" | "dataset">("file");
  const [results, setResults] = useState<RobustnessResult[]>([]);
  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);

  // Spread over the dataset: neighbours are often the same speaker
  const sample = useMemo(() => {
    const count = Math.min(SAMPLE, rows.length);
    return Array.from({ length: count }, (_, i) => rowFilename(rows[Math.floor((i * rows.length) / count)]));
  }, [rows]);

  const start = async (references: AudioReference[]) => {
    controller.current?.abort();
    const { signal } = (controller.current = new AbortController());
    setResults([]);
    setError(null);
    setIsRunning(true);
    let failed = 0;
    for (const reference of references) {
      try {
        const result = await postJson("/robustness", { model, kind, ...reference }, signal);
        if (signal.aborted) return;
        setResults(before => [...before, result]);
      } catch (err) {
        if (signal.aborted) return;
        console.error("Robustness test failed:", err);
        failed++;
        setError(references.length === 1 || failed === references.length
          ? (err instanceof Error ? err.message : "Unknown error")
          : `${failed} of ${references.length} files could not be tested`);
      }
    }
    setIsRunning(false);
  };
  const startRef = useRef(start);
  startRef.current = start;

  // One file is quick enough to start by itself
  useEffect(() => {
    controller.current?.abort();
    setResults([]);
    setError(null);
    setIsRunning(false);
    const reference = audioReference(selectedFile, dataset);
    if (scope === "file" && reference) startRef.current([reference]);
    return () => controller.current?.abort();
  }, [selectedFile, model, dataset, kind, scope]);

  const { label, xLabel, level } = KINDS[kind];
  const average = averageRobustness(results);
  const transcripts = isTranscription(model);
  const single = scope === "file" ? results[0] : undefined;
  const series: Series[] = !average ? [] : transcripts
    ? [{ name: "Word error rate", color: colors.series[0], values: average.map(point => point.error_rate) }]
    : [
        ...(scope === "dataset" ? [{ name: "Share of files predicted right", color: colors.series[0], values: average.map(point => point.accuracy) }] : []),
        { name: single ? `Probability of "${single.reference}"` : "Probability of the right emotion", color: scope === "dataset" ? colors.series[1] : colors.series[0], values: average.map(point => point.probability), dashed: scope === "dataset" },
      ];
  const compared = results.every(result => result.reference_is_label)
    ? "the dataset's reference"
    : results.some(result => result.reference_is_label) ? "the reference, or the prediction for the unchanged clip where there is none"
    : "the prediction for the unchanged clip, as there is no reference";

  return (
    <Card>
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between gap-2">
          <CardTitle className="text-sm">Robustness</CardTitle>
          {single && !isRunning && (
            <AskButton title="Robustness, step by step" attachment={() => {
              const clip = clipArguments(selectedFile, dataset);
              return clip && resultAttachment(`${modelLabel(model)} with changed ${kind}: ${clip.args.file}`, "clip_robustness", { model, change: kind, ...clip.args }, clip.uploads);
            }} />
          )}
        </div>
        <p className="text-xs text-muted-foreground">What happens to the prediction as the audio gets noisier, higher, lower, faster or slower.</p>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="flex flex-wrap items-center gap-4">
          <ToggleGroup type="single" size="sm" value={kind} onValueChange={value => value && setKind(value as Kind)} aria-label="What to change">
            {(Object.keys(KINDS) as Kind[]).map(id => <ToggleGroupItem key={id} value={id} className="h-7 text-xs">{KINDS[id].label}</ToggleGroupItem>)}
          </ToggleGroup>
          <ToggleGroup type="single" size="sm" value={scope} onValueChange={value => value && setScope(value as "file" | "dataset")} aria-label="Which files">
            <ToggleGroupItem value="file" className="h-7 text-xs">This file</ToggleGroupItem>
            <ToggleGroupItem value="dataset" className="h-7 text-xs" disabled={rows.length === 0}>{sample.length || SAMPLE} files of the dataset</ToggleGroupItem>
          </ToggleGroup>
          {scope === "dataset" && (
            <Button size="sm" variant="outline" className="h-7 text-xs"
              disabled={isRunning}
              onClick={() => start(sample.map(file => ({ dataset, dataset_file: file })))}>
              {results.length > 0 ? "Run again" : "Run"}
            </Button>
          )}
        </div>

        {scope === "file" && !audioReference(selectedFile, dataset) && <p className="text-xs text-center text-muted-foreground py-8">Select an audio file to test.</p>}
        {isRunning && (
          <JobStatus
            label={scope === "file" ? "Predicting every step" : "Predicting every step of every file"}
            {...(scope === "dataset" ? { done: results.length, total: sample.length } : {})}
            onCancel={() => { controller.current?.abort(); setIsRunning(false); }}
          />
        )}
        {error && <p className="text-xs text-destructive">{error}</p>}

        {average && (
          <>
            <LineChart
              title={`${label}: ${transcripts ? "word error rate" : "emotion"}, ${single ? "this file" : `average of ${results.length} files`}`}
              filename={`robustness_${kind}_${model}_${dataset}`}
              points={average.map(point => level(point.level))}
              xLabel={xLabel}
              yLabel={transcripts ? "Word error rate" : "Share"}
              yMax={transcripts ? undefined : 1}
              format={value => percent(value, 0)}
              series={series}
              help={
                <>
                  <p>Each point is the same audio, changed a little more. The dashed vertical line marks the unchanged clip.</p>
                  <p>{transcripts
                    ? "The height is the share of words that come out wrong: a line that stays low is good, a steep rise shows where the model breaks down."
                    : "The height is how often, or how surely, the model gives the right emotion: a line that stays high is good, a steep fall shows where the model breaks down."}</p>
                </>
              }
              reference={{ index: average.findIndex(point => point.level === null), label: "the unchanged clip" }}
            />
            <p className="text-xs text-muted-foreground">Compared with {compared}.</p>
          </>
        )}
        {single && (
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-muted-foreground border-b border-border">
                <th className="font-medium py-1 pr-3">{label}</th>
                <th className="font-medium pr-3">Prediction</th>
                <th className="font-medium text-right">{transcripts ? "WER" : `P(${single.reference})`}</th>
              </tr>
            </thead>
            <tbody>
              {single.points.map((point, i) => (
                <tr key={i} className={`border-b border-border align-top ${point.level === null ? "bg-muted/50" : ""}`}>
                  <td className="py-1 pr-3 whitespace-nowrap">{level(point.level)}</td>
                  <td className="py-1 pr-3">
                    {point.prediction || <i className="text-muted-foreground">nothing</i>}
                    {point.correct === false && <span className="text-red-700"> (not {single.reference})</span>}
                  </td>
                  <td className="py-1 text-right tabular-nums">
                    {transcripts ? (point.word_error_rate == null ? "–" : percent(point.word_error_rate, 0)) : percent(point.probability ?? 0, 0)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </CardContent>
    </Card>
  );
};
