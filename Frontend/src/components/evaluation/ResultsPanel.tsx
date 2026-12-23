import { useState } from "react";
import { Download, FileText } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { datasetLabel } from "@/lib/datasets";
import { exportEvaluation, type Evaluation } from "@/lib/evaluation";
import { modelLabel } from "@/lib/models";
import { EvaluationSummary } from "./EvaluationSummary";
import { FileResults } from "./FileResults";

interface ResultsPanelProps {
  model: string;
  dataset: string;
  evaluation: Evaluation | null;
  error: string | null;
  onFileSelect: (filename: string) => void;
  selectedFile?: string | null;
}

/** How the chosen model does on the chosen dataset as a whole. */
export const ResultsPanel = ({ model, dataset, evaluation, error, onFileSelect, selectedFile }: ResultsPanelProps) => {
  const [chosenCell, setCell] = useState<{ reference: string; predicted: string; of: string } | null>(null);
  // A cell belongs to one confusion matrix
  const cell = chosenCell?.of === `${model} ${dataset}` ? chosenCell : null;

  const message = (text: string) => (
    <Card><CardContent className="p-6 text-center text-xs text-muted-foreground">{text}</CardContent></Card>
  );
  if (dataset === "custom") return message("Choose a dataset to see results. Uploaded files have no reference to compare with.");
  if (error) return <Card><CardContent className="p-6 text-center text-xs text-destructive">{error}</CardContent></Card>;
  if (!evaluation) return message("Loading results…");
  if (evaluation.labelled_files === 0) {
    return message(evaluation.task === "transcription"
      ? "This dataset has no transcripts to compare with. For a dataset of your own, add them under Manage Datasets."
      : "This dataset has no emotion labels to compare with. For a dataset of your own, add them under Manage Datasets.");
  }

  const files = cell && evaluation.task === "emotion"
    ? evaluation.files.filter(f => f.reference === cell.reference && f.predicted === cell.predicted)
    : evaluation.files;
  const isComplete = evaluation.predicted_files >= evaluation.labelled_files;

  return (
    <div className="space-y-3">
      <Card>
        <CardHeader className="pb-2">
          <div className="flex items-center justify-between gap-2">
            <CardTitle className="text-sm">{modelLabel(model)} on {datasetLabel(dataset)}</CardTitle>
            <div className="flex gap-1.5">
              <Button size="sm" variant="outline" className="h-6 text-xs" disabled={evaluation.files.length === 0} onClick={() => exportEvaluation(evaluation)}>
                <Download className="h-3 w-3 mr-1" />CSV
              </Button>
              <Button size="sm" variant="outline" className="h-6 text-xs" asChild>
                <a href={`/report?${new URLSearchParams({ model, dataset })}`} target="_blank" rel="noreferrer">
                  <FileText className="h-3 w-3 mr-1" />Report (PDF)
                </a>
              </Button>
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          {!isComplete && (
            <div className="space-y-1">
              <Progress value={(evaluation.predicted_files / evaluation.labelled_files) * 100} className="h-1.5" aria-label="Files scored" />
              <p className="text-xs text-muted-foreground">
                Based on {evaluation.predicted_files} of {evaluation.labelled_files} files so far.
              </p>
            </div>
          )}
          {evaluation.files.length > 0 && (
            <EvaluationSummary evaluation={evaluation} cell={cell}
              onCell={(reference, predicted) => setCell(
                cell?.reference === reference && cell.predicted === predicted ? null : { reference, predicted, of: `${model} ${dataset}` })} />
          )}
        </CardContent>
      </Card>
      {evaluation.files.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <CardTitle className="text-sm">
                {cell ? `${cell.reference} predicted as ${cell.predicted}` : evaluation.task === "transcription" ? "Worst files first" : "Mistakes first, the most confident at the top"}
              </CardTitle>
              {cell && <Button size="sm" variant="ghost" className="h-6 text-xs" onClick={() => setCell(null)}>Show all files</Button>}
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <FileResults key={`${model} ${dataset} ${cell?.reference} ${cell?.predicted}`} task={evaluation.task} files={files} onSelect={onFileSelect} selected={selectedFile} />
          </CardContent>
        </Card>
      )}
    </div>
  );
};
