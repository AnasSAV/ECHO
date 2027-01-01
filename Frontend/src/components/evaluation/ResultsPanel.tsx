import { useState } from "react";
import { Download, FileText } from "lucide-react";
import { AskButton } from "@/components/assistant/AskButton";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { resultAttachment } from "@/lib/assistant";
import { datasetLabel } from "@/lib/datasets";
import { columnLabel, exportEvaluation, type EmotionResult, type Evaluation, type TranscriptResult } from "@/lib/evaluation";
import { modelLabel } from "@/lib/models";
import { EvaluationSummary } from "./EvaluationSummary";
import { FileResults } from "./FileResults";
import { GroupResults } from "./GroupResults";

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
  const [splitColumn, setSplitColumn] = useState<string | null>(null);
  // By name: the order of the groups changes while predictions come in
  const [chosenGroup, setGroup] = useState<{ column: string; name: string; of: string } | null>(null);
  const groupSplit = chosenGroup?.of === `${model} ${dataset}` ? evaluation?.grouped.find(s => s.column === chosenGroup.column) : undefined;
  const groupIndex = groupSplit ? groupSplit.groups.findIndex(g => g.name === chosenGroup?.name) : -1;
  const group = groupSplit?.groups[groupIndex];
  const showAll = () => { setCell(null); setGroup(null); };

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

  const all: (TranscriptResult | EmotionResult)[] = evaluation.files;
  const files = cell && evaluation.task === "emotion"
    ? evaluation.files.filter(f => f.reference === cell.reference && f.predicted === cell.predicted)
    : group ? all.filter((_, i) => groupSplit?.members[i] === groupIndex)
    : all;
  const filesTitle = cell ? `${cell.reference} predicted as ${cell.predicted}` : group ? `${columnLabel(groupSplit!.column)}: ${group.name}`
    : evaluation.task === "transcription" ? "Worst files first" : "Mistakes first, the most confident at the top";
  const isComplete = evaluation.predicted_files >= evaluation.labelled_files;

  return (
    <div className="space-y-3">
      <Card>
        <CardHeader className="pb-2">
          <div className="flex items-center justify-between gap-2">
            <CardTitle className="text-sm">{modelLabel(model)} on {datasetLabel(dataset)}</CardTitle>
            <div className="flex gap-1.5">
              {evaluation.files.length > 0 && (
                <AskButton title="Overall results" attachment={() => resultAttachment(
                  `Results of ${modelLabel(model)} on ${datasetLabel(dataset)}`, "dataset_results", { model, dataset })} />
              )}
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
              onCell={(reference, predicted) => {
                showAll();
                if (cell?.reference !== reference || cell.predicted !== predicted) setCell({ reference, predicted, of: `${model} ${dataset}` });
              }} />
          )}
        </CardContent>
      </Card>
      {evaluation.grouped.length > 0 && (
        <Card>
          <CardHeader className="pb-2"><CardTitle className="text-sm">Results by group</CardTitle></CardHeader>
          <CardContent>
            <GroupResults evaluation={evaluation} column={splitColumn} onColumn={column => { setSplitColumn(column); setGroup(null); }}
              selected={group ? groupIndex : null}
              onSelect={(column, index) => {
                const name = evaluation.grouped.find(s => s.column === column)!.groups[index].name;
                showAll();
                if (group?.name !== name) setGroup({ column, name, of: `${model} ${dataset}` });
              }} />
          </CardContent>
        </Card>
      )}
      {evaluation.files.length > 0 && (
        <Card>
          <CardHeader className="pb-2">
            <div className="flex items-center justify-between">
              <CardTitle className="text-sm">
                {filesTitle}
              </CardTitle>
              <div className="flex items-center gap-1.5">
                <AskButton title={filesTitle} attachment={() => resultAttachment(
                  `${modelLabel(model)} on ${datasetLabel(dataset)}: ${cell ? `${cell.reference} predicted as ${cell.predicted}` : group ? `files with ${columnLabel(groupSplit!.column).toLowerCase()} ${group.name}` : "worst files"}`, "find_files",
                  { model, dataset, count: 12, ...(cell ? { label: cell.reference, predicted: cell.predicted } : group ? { column: groupSplit!.column, value: group.name } : {}) })} />
                {(cell || group) && <Button size="sm" variant="ghost" className="h-6 text-xs" onClick={showAll}>Show all files</Button>}
              </div>
            </div>
          </CardHeader>
          <CardContent className="overflow-x-auto">
            <FileResults key={`${model} ${dataset} ${cell?.reference} ${cell?.predicted} ${group?.name}`} task={evaluation.task} files={files} onSelect={onFileSelect} selected={selectedFile} />
          </CardContent>
        </Card>
      )}
    </div>
  );
};
