import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { AttentionVisualization } from "../visualization/AttentionVisualization";
import { EmotionAttention } from "../visualization/EmotionAttention";
import { SaliencyVisualization } from "../visualization/SaliencyVisualization";
import { ComparePanel, type ModelPrediction } from "../analysis/ComparePanel";
import { PerturbationTools } from "../analysis/PerturbationTools";
import { RobustnessPanel } from "../analysis/RobustnessPanel";
import { ResultsPanel } from "../evaluation/ResultsPanel";
import { WordStrip } from "../predictions/WordStrip";
import type { SpokenWord } from "@/hooks/useWords";
import type { DatasetRow } from "@/lib/datasetRows";
import type { Evaluation } from "@/lib/evaluation";
import { isTranscription } from "@/lib/models";
import type { PerturbationResult, UploadedFile } from "@/types/api";

const TABS = [
  { id: "saliency", label: "Saliency" },
  { id: "attention", label: "Attention" },
  { id: "perturbation", label: "Perturbation" },
  { id: "robustness", label: "Robustness" },
  { id: "compare", label: "Compare" },
  { id: "results", label: "Results" },
];
const DEFAULT_TAB = TABS[0].id;
// Tabs about the words of the selected clip
const WORD_TABS = ["saliency", "attention"];

interface PredictionPanelProps {
  selectedFile?: UploadedFile | null;
  selectedEmbeddingFile?: string | null;
  model: string;
  dataset: string;
  rows: DatasetRow[];
  tab?: string;
  onTabChange: (tab: string) => void;
  words: SpokenWord[] | null;
  wordIndex: number | null;
  onWordChange: (index: number | null) => void;
  onPlay: (start: number, end: number) => void;
  prediction: ModelPrediction;
  evaluation: Evaluation | null;
  evaluationError: string | null;
  onDatasetFileSelect: (filename: string) => void;
  onPerturbationComplete?: (result: PerturbationResult) => void;
  onPredictionRefresh?: (file: UploadedFile, prediction: string) => void;
}

export const PredictionPanel = ({
  selectedFile, selectedEmbeddingFile, model, dataset, rows, tab, onTabChange, words, wordIndex, onWordChange, onPlay,
  prediction, evaluation, evaluationError, onDatasetFileSelect, onPerturbationComplete, onPredictionRefresh,
}: PredictionPanelProps) => {
  const selection = selectedFile || selectedEmbeddingFile;
  const active = TABS.some(({ id }) => id === tab) ? tab! : DEFAULT_TAB;

  return (
    <div className="h-full bg-panel-background border-t border-border">
      <Tabs value={active} onValueChange={onTabChange} className="h-full flex flex-col">
        <div className="bg-panel-header border-b border-border px-3 py-2">
          <TabsList className="h-7 grid w-full grid-cols-6 bg-muted">
            {TABS.map(({ id, label }) => <TabsTrigger key={id} value={id} className="text-xs px-1">{label}</TabsTrigger>)}
          </TabsList>
        </div>

        {words && words.length > 0 && WORD_TABS.includes(active) && (
          <WordStrip words={words} selected={wordIndex !== null && wordIndex < words.length ? wordIndex : null} onSelect={onWordChange} onPlay={onPlay} />
        )}

        <div className="flex-1 min-h-0 overflow-auto bg-background">
          <TabsContent value="saliency" className="m-0 p-3">
            <SaliencyVisualization
              selectedFile={selection}
              model={model}
              dataset={dataset}
              wordIndex={wordIndex}
              onWordChange={onWordChange}
            />
          </TabsContent>

          <TabsContent value="attention" className="m-0 p-3">
            {isTranscription(model)
              ? <AttentionVisualization key={model} selectedFile={selection} model={model} dataset={dataset} wordIndex={wordIndex} onWordChange={onWordChange} />
              : <EmotionAttention key={model} selectedFile={selection} model={model} dataset={dataset} />}
          </TabsContent>

          <TabsContent value="perturbation" className="m-0 p-3">
            <PerturbationTools
              selectedFile={selectedFile ?? null}
              onPerturbationComplete={onPerturbationComplete}
              onPredictionRefresh={onPredictionRefresh}
              model={model}
              dataset={dataset}
            />
          </TabsContent>

          <TabsContent value="robustness" className="m-0 p-3">
            <RobustnessPanel selectedFile={selection} model={model} dataset={dataset} rows={rows} />
          </TabsContent>

          <TabsContent value="compare" className="m-0 p-3">
            <ComparePanel
              selection={selection} model={model} dataset={dataset} rows={rows}
              prediction={prediction} evaluation={evaluation} onFileSelect={onDatasetFileSelect}
            />
          </TabsContent>

          <TabsContent value="results" className="m-0 p-3">
            <ResultsPanel
              model={model} dataset={dataset} evaluation={evaluation} error={evaluationError}
              onFileSelect={onDatasetFileSelect} selectedFile={selectedFile?.filename}
            />
          </TabsContent>
        </div>
      </Tabs>
    </div>
  );
};
