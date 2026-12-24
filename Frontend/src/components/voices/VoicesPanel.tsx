import type { AudioSelection } from "@/lib/audioFiles";
import type { DatasetRow } from "@/lib/datasetRows";
import { VoiceAccuracyCard } from "./VoiceAccuracyCard";
import { VoiceComparisonCard } from "./VoiceComparisonCard";
import { VoiceSearchCard } from "./VoiceSearchCard";

interface VoicesPanelProps {
  selection: AudioSelection;
  /** Only names the job; the voices are the same for every model */
  model: string;
  dataset: string;
  rows: DatasetRow[];
  onFileSelect: (filename: string) => void;
}

/** Who speaks: a model of its own, independent of the one chosen above. */
export const VoicesPanel = ({ selection, model, dataset, rows, onFileSelect }: VoicesPanelProps) => (
  <div className="space-y-3">
    <VoiceComparisonCard selection={selection} dataset={dataset} />
    <VoiceSearchCard key={`search ${dataset}`} selection={selection} model={model} dataset={dataset} rows={rows} onFileSelect={onFileSelect} />
    <VoiceAccuracyCard key={`accuracy ${dataset}`} model={model} dataset={dataset} rows={rows} />
  </div>
);
