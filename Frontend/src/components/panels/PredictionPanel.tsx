import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { SaliencyVisualization } from "../visualization/SaliencyVisualization";
import { AttentionVisualization } from "../visualization/AttentionVisualization";
import { PerturbationTools } from "../analysis/PerturbationTools";
import type { PerturbationResult, UploadedFile } from "@/types/api";

interface PredictionPanelProps {
  selectedFile?: UploadedFile | null;
  selectedEmbeddingFile?: string | null;
  model?: string;
  dataset?: string;
  onPerturbationComplete?: (result: PerturbationResult) => void;
  onPredictionRefresh?: (file: UploadedFile, prediction: string) => void;
}

export const PredictionPanel = ({ selectedFile, selectedEmbeddingFile, model, dataset, onPerturbationComplete, onPredictionRefresh }: PredictionPanelProps) => {
  const hasAttention = !!model && model.includes('whisper');

  return (
    <div className="h-full bg-panel-background border-t border-border">
      <Tabs defaultValue="saliency" className="h-full">
        <div className="bg-panel-header border-b border-border px-3 py-2">
          <TabsList className={`h-7 grid w-full ${hasAttention ? 'grid-cols-3' : 'grid-cols-2'} bg-muted`}>
            <TabsTrigger value="saliency" className="text-xs">Saliency</TabsTrigger>
            {hasAttention && <TabsTrigger value="attention" className="text-xs">Attention</TabsTrigger>}
            <TabsTrigger value="perturbation" className="text-xs">Perturbation</TabsTrigger>
          </TabsList>
        </div>

        <div className="h-[calc(100%-2.5rem)] overflow-auto bg-background">
          <TabsContent value="saliency" className="m-0 h-full">
            <div className="p-3">
              <SaliencyVisualization
                selectedFile={selectedFile || selectedEmbeddingFile}
                model={model}
                dataset={dataset}
              />
            </div>
          </TabsContent>

          {hasAttention && (
            <TabsContent value="attention" className="m-0 h-full">
              <div className="p-3">
                <AttentionVisualization
                  selectedFile={selectedFile || selectedEmbeddingFile}
                  model={model}
                  dataset={dataset}
                />
              </div>
            </TabsContent>
          )}

          <TabsContent value="perturbation" className="m-0 h-full">
            <div className="p-3">
              <PerturbationTools
                selectedFile={selectedFile ?? null}
                onPerturbationComplete={onPerturbationComplete}
                onPredictionRefresh={onPredictionRefresh}
                model={model}
                dataset={dataset}
              />
            </div>
          </TabsContent>
        </div>
      </Tabs>
    </div>
  );
};
