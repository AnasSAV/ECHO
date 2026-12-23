import type { ReactNode } from "react";
import { ConfusionMatrix } from "@/components/charts/ConfusionMatrix";
import { percent, type EmotionEvaluation, type Evaluation, type TranscriptEvaluation } from "@/lib/evaluation";
import { StatTile } from "./StatTile";

interface EvaluationSummaryProps {
  evaluation: Evaluation;
  onCell?: (reference: string, predicted: string) => void;
  cell?: { reference: string; predicted: string } | null;
}

const Tiles = ({ children }: { children: ReactNode }) => (
  <div className="grid grid-cols-2 md:grid-cols-4 gap-2 print:grid-cols-4">{children}</div>
);

const TranscriptSummary = ({ evaluation: e }: { evaluation: TranscriptEvaluation }) => (
  <Tiles>
    <StatTile label="Word error rate" value={percent(e.word_error_rate)} note={`${e.wrong_words + e.missing_words + e.extra_words} errors in ${e.words} words`} />
    <StatTile label="Transcripts without errors" value={percent(e.exact_match_rate, 0)} note={`of ${e.files.length} files`} />
    <StatTile label="Median file" value={percent(e.median_word_error_rate)} note="word error rate" />
    <StatTile label="Kinds of error" value={`${e.wrong_words} / ${e.missing_words} / ${e.extra_words}`} note="wrong / missing / extra words" />
  </Tiles>
);

const EmotionSummary = ({ evaluation: e, onCell, cell }: EvaluationSummaryProps & { evaluation: EmotionEvaluation }) => (
  <div className="space-y-4">
    <Tiles>
      <StatTile label="Accuracy" value={percent(e.accuracy)} note={`${e.files.filter(f => f.correct).length} of ${e.files.length} files`} />
      <StatTile label="Average over emotions" value={percent(e.balanced_accuracy)} note="every emotion counts the same" />
      <StatTile label="Mean confidence" value={percent(e.mean_confidence)} note={e.mean_confidence > e.accuracy + 0.1 ? "too sure of itself" : e.mean_confidence < e.accuracy - 0.1 ? "less sure than it could be" : "close to its accuracy"} />
      <StatTile label="Always the same answer" value={percent(e.most_common_share)} note="accuracy of guessing one emotion" />
    </Tiles>
    {e.dataset_in_training && (
      <p className="text-xs rounded border border-amber-300 bg-amber-50 text-amber-900 p-2">
        The model was trained on this dataset, so these results are far better than on new recordings. CREMA-D is new to it.
      </p>
    )}
    <div className="flex flex-wrap items-start gap-6">
      <div className="min-w-0 flex-1 basis-[420px]">
        <ConfusionMatrix labels={e.labels} counts={e.confusion} onSelect={onCell} selected={cell} filename={`confusion_${e.model}_${e.dataset}`} />
      </div>
      <table className="text-xs">
        <thead>
          <tr className="text-muted-foreground text-left">
            <th className="font-medium pr-4 pb-1">Emotion</th>
            <th className="font-medium pr-4 pb-1 text-right">Files</th>
            <th className="font-medium pr-4 pb-1 text-right" title="Share of the emotion's files that were recognised">Recall</th>
            <th className="font-medium pb-1 text-right" title="Share of the predictions of this emotion that were right">Precision</th>
          </tr>
        </thead>
        <tbody className="tabular-nums">
          {e.per_class.map(c => (
            <tr key={c.label} className="border-t border-border">
              <td className="pr-4 py-1">{c.label}</td>
              <td className="pr-4 text-right">{c.files}</td>
              <td className="pr-4 text-right">{c.recall === null ? "–" : percent(c.recall, 0)}</td>
              <td className="text-right">{c.precision === null ? "–" : percent(c.precision, 0)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
    {e.unknown_labels > 0 && (
      <p className="text-xs text-muted-foreground">
        {e.unknown_labels} files are left out: the model has no class for their label.
      </p>
    )}
  </div>
);

export const EvaluationSummary = ({ evaluation, onCell, cell }: EvaluationSummaryProps) =>
  evaluation.task === "transcription"
    ? <TranscriptSummary evaluation={evaluation} />
    : <EmotionSummary evaluation={evaluation} onCell={onCell} cell={cell} />;
