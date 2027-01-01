import { useEffect, useRef, useState, type ReactNode } from "react";
import { Play } from "lucide-react";
import { AskButton } from "@/components/assistant/AskButton";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { JobStatus } from "@/components/common/JobStatus";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { TranscriptDiff } from "@/components/predictions/TranscriptDiff";
import { StatTile } from "@/components/evaluation/StatTile";
import { useEvaluation } from "@/hooks/useEvaluation";
import { usePredictions } from "@/hooks/usePredictions";
import { postJson } from "@/lib/api";
import { chartAttachment, resultAttachment } from "@/lib/assistant";
import { runJob } from "@/lib/jobs";
import type { AudioSelection } from "@/lib/audioFiles";
import { outputsNumbers } from "@/lib/chartNumbers";
import { datasetLabel } from "@/lib/datasets";
import { rowFilename, type DatasetRow } from "@/lib/datasetRows";
import { compareEvaluations, percent, type Evaluation } from "@/lib/evaluation";
import { allModels, isTranscription, modelLabel } from "@/lib/models";
import { diffWords } from "@/lib/wordDiff";
import type { Wav2Vec2Prediction, WhisperPrediction } from "@/types/api";

export interface ModelPrediction {
  wav2vecPrediction: Wav2Vec2Prediction | null;
  whisperPrediction: WhisperPrediction | null;
  isLoading: boolean;
  error: string | null;
}

interface ComparePanelProps {
  selection: AudioSelection;
  model: string;
  dataset: string;
  rows: DatasetRow[];
  /** What the chosen model says about the selected file and the dataset */
  prediction: ModelPrediction;
  evaluation: Evaluation | null;
  onFileSelect: (filename: string) => void;
}

const nothing = () => {};

const OnePrediction = ({ model, prediction }: { model: string; prediction: ModelPrediction }) => {
  const { whisperPrediction: transcript, wav2vecPrediction: emotion, isLoading, error } = prediction;
  let content: ReactNode = null;
  if (error) content = <p className="text-xs text-destructive">{error}</p>;
  else if (isLoading) content = <p className="text-xs text-muted-foreground">Predicting…</p>;
  else if (transcript) {
    content = (
      <>
        {transcript.diff ? <TranscriptDiff steps={transcript.diff} /> : <p className="text-xs">{transcript.predicted_transcript}</p>}
        {transcript.word_error_rate !== null && <p className="text-xs text-muted-foreground">Word error rate {percent(transcript.word_error_rate)}</p>}
      </>
    );
  } else if (emotion) {
    content = (
      <>
        <p className="text-xs">
          <b className="capitalize">{emotion.predicted_emotion}</b> ({percent(emotion.confidence, 0)})
          {emotion.is_correct === true && <span className="text-green-800"> Correct</span>}
          {emotion.is_correct === false && <span className="text-red-700"> Wrong, the label is {emotion.ground_truth_emotion}</span>}
        </p>
        <p className="text-xs text-muted-foreground">
          {Object.entries(emotion.probabilities).sort(([, a], [, b]) => b - a).slice(1, 4).map(([name, p]) => `${name} ${percent(p, 0)}`).join(" · ")}
        </p>
      </>
    );
  }
  return (
    <div className="rounded border border-border p-2.5 space-y-1.5 text-xs min-w-0">
      <div className="font-medium">{modelLabel(model)}</div>
      {content}
    </div>
  );
};

/** Another model of the same kind next to the chosen one: on the selected file, and on the whole dataset. */
export const ComparePanel = ({ selection, model, dataset, rows, prediction, evaluation, onFileSelect }: ComparePanelProps) => {
  const transcripts = isTranscription(model);
  const others = allModels().filter(other => other.id !== model && isTranscription(other.id) === transcripts);
  const [chosen, setChosen] = useState<string | null>(null);
  const second = others.find(other => other.id === chosen)?.id ?? others[0]?.id ?? null;
  if (!second) {
    return (
      <Card>
        <CardContent className="p-6 text-xs text-muted-foreground space-y-2">
          <p className="text-xs">There is no other {transcripts ? "transcription" : "emotion"} model to compare {modelLabel(model)} with.</p>
          <p className="text-xs">
            Add models from Hugging Face with the backend setting <code>EXTRA_MODELS</code>, for example{" "}
            <code>emotion:superb/hubert-base-superb-er</code>, and restart the backend.
          </p>
        </CardContent>
      </Card>
    );
  }
  return (
    <Comparison
      // Another pair starts from nothing
      key={`${model} ${second} ${dataset}`}
      {...{ selection, model, second, dataset, rows, prediction, evaluation, onFileSelect }}
      picker={
        <Select value={second} onValueChange={setChosen}>
          <SelectTrigger className="w-44 h-7 text-xs" aria-label="Model to compare with"><SelectValue /></SelectTrigger>
          <SelectContent>{others.map(other => <SelectItem key={other.id} value={other.id}>{other.label}</SelectItem>)}</SelectContent>
        </Select>
      }
    />
  );
};

const Comparison = ({ selection, model, second, dataset, rows, prediction, evaluation, onFileSelect, picker }: ComparePanelProps & { second: string; picker: ReactNode }) => {
  const other = usePredictions({ selection, model: second, dataset, perturbation: null, onPrediction: nothing });
  const [version, setVersion] = useState(0);
  const { evaluation: otherEvaluation } = useEvaluation(second, dataset, version);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [message, setMessage] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);

  const runDataset = async () => {
    const { signal } = (controller.current = new AbortController());
    setMessage(null);
    try {
      const { missing_files } = await postJson("/inferences/batch-check", { model: second, dataset, files: rows.map(rowFilename) }, signal);
      if (missing_files.length > 0) {
        let shown = 0;
        const { failed } = await runJob({ kind: "predictions", model: second, dataset, files: missing_files }, signal, ({ done, total }) => {
          setProgress({ done, total });
          if (done - shown >= 10) {
            shown = done;
            setVersion(v => v + 1);
          }
        });
        if (failed > 0) setMessage(`${failed} files could not be predicted`);
      }
    } catch (err) {
      if (signal.aborted) return;
      console.error("Predicting the dataset failed:", err);
      setMessage(err instanceof Error ? err.message : "Unknown error");
    }
    setProgress(null);
    setVersion(v => v + 1);
  };
  const stop = () => {
    controller.current?.abort();
    setProgress(null);
    setVersion(v => v + 1);
  };

  const comparison = evaluation && otherEvaluation ? compareEvaluations(evaluation, otherEvaluation) : null;
  const measure = isTranscription(model) ? "Word error rate" : "Accuracy";
  const mineFull = prediction.whisperPrediction ?? prediction.wav2vecPrediction;
  const theirsFull = other.whisperPrediction ?? other.wav2vecPrediction;
  const mine = prediction.whisperPrediction?.predicted_transcript;
  const theirs = other.whisperPrediction?.predicted_transcript;
  const missing = otherEvaluation ? otherEvaluation.labelled_files - otherEvaluation.predicted_files : 0;

  return (
    <div className="space-y-3">
      <Card>
        <CardHeader className="pb-2">
          <div className="flex items-center gap-3">
            <CardTitle className="text-sm">{modelLabel(model)} compared with</CardTitle>
            {picker}
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          {selection ? (
            <>
              <div className="flex items-center justify-between gap-2 text-xs font-medium">
                The selected file
                {mineFull && theirsFull && !prediction.isLoading && !other.isLoading && (
                  <AskButton title="The two models on the selected file" attachment={() => {
                    const numbers = outputsNumbers([modelLabel(model), modelLabel(second)], [mineFull, theirsFull]);
                    return chartAttachment(`${modelLabel(model)} and ${modelLabel(second)} on ${typeof selection === "string" ? selection : selection.filename}`, numbers, numbers.about);
                  }} />
                )}
              </div>
              <div className="grid grid-cols-1 lg:grid-cols-2 gap-2">
                <OnePrediction model={model} prediction={prediction} />
                <OnePrediction model={second} prediction={other} />
              </div>
              {mine !== undefined && theirs !== undefined && !prediction.isLoading && !other.isLoading && (
                <div className="text-xs space-y-1">
                  <div className="font-medium">Where they differ</div>
                  <TranscriptDiff steps={diffWords(mine, theirs)} referenceName={modelLabel(model)} predictedName={modelLabel(second)} />
                </div>
              )}
            </>
          ) : <p className="text-xs text-muted-foreground">Select an audio file to see both predictions.</p>}
        </CardContent>
      </Card>

      {dataset !== "custom" && (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between gap-2">
              <CardTitle className="text-sm">On {datasetLabel(dataset)}</CardTitle>
              {comparison && (
                <AskButton title="The two models on the whole dataset" className="ml-auto" attachment={() => resultAttachment(
                  `${modelLabel(model)} and ${modelLabel(second)} on ${datasetLabel(dataset)}`, "compare_models", { first_model: model, second_model: second, dataset })} />
              )}
              {!progress && missing > 0 && (
                <Button size="sm" variant="outline" onClick={runDataset}><Play className="h-3 w-3" />Run {modelLabel(second)} on {missing} files</Button>
              )}
            </div>
          </CardHeader>
          <CardContent className="space-y-3 text-xs">
            {progress && (
              <>
                <JobStatus label={`Predicting with ${modelLabel(second)}`} done={progress.done} total={progress.total} onCancel={stop} />
                <p className="text-xs text-muted-foreground mb-0">This stops when you leave the tab; what is done is kept.</p>
              </>
            )}
            {message && <p className="text-xs text-destructive">{message}</p>}
            {comparison ? (
              <>
                <div className="grid grid-cols-2 md:grid-cols-4 gap-2">
                  <StatTile label={`${measure}, ${modelLabel(model)}`} value={percent(comparison.first)} />
                  <StatTile label={`${measure}, ${modelLabel(second)}`} value={percent(comparison.second)} />
                  <StatTile label={`${modelLabel(model)} is better on`} value={comparison.firstBetter} note="files" />
                  <StatTile label={`${modelLabel(second)} is better on`} value={comparison.secondBetter} note="files" />
                </div>
                <p className="text-xs text-muted-foreground">On the {comparison.files} files that both models have predicted.</p>
                {comparison.differing.length > 0 && (
                  <div className="overflow-auto max-h-96">
                    <table className="w-full">
                      <thead>
                        <tr className="text-left text-muted-foreground border-b border-border">
                          <th className="font-medium py-1 pr-3">Files that differ most</th>
                          <th className="font-medium pr-3">Reference</th>
                          <th className="font-medium pr-3">{modelLabel(model)}</th>
                          <th className="font-medium">{modelLabel(second)}</th>
                        </tr>
                      </thead>
                      <tbody>
                        {comparison.differing.slice(0, 50).map(file => (
                          <tr key={file.filename} className="border-b border-border align-top">
                            <td className="py-1 pr-3"><button className="font-mono text-left text-primary hover:underline" onClick={() => onFileSelect(file.filename)}>{file.filename}</button></td>
                            <td className="py-1 pr-3">{file.reference}</td>
                            {([["first", "firstError", "secondError"], ["second", "secondError", "firstError"]] as const).map(([text, own, others]) => (
                              <td key={text} className="py-1 pr-3">
                                {file[text] || <i className="text-muted-foreground">nothing</i>}{" "}
                                <span className={file[own] < file[others] ? "text-green-800 whitespace-nowrap" : "text-red-700 whitespace-nowrap"}>
                                  ({isTranscription(model) ? `WER ${percent(file[own], 0)}` : file[own] === 0 ? "correct" : "wrong"})
                                </span>
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </>
            ) : !progress && (
              <p className="text-xs text-muted-foreground">
                {evaluation?.labelled_files === 0 ? "This dataset has no reference to compare with." : "No file has been predicted by both models yet."}
              </p>
            )}
          </CardContent>
        </Card>
      )}
    </div>
  );
};
