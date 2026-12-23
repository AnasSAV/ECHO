import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import { Toolbar } from "./Toolbar";
import { EmbeddingPanel } from "../panels/EmbeddingPanel";
import { AudioDatasetPanel } from "../panels/AudioDatasetPanel";
import { DatapointEditorPanel } from "../panels/DatapointEditorPanel";
import { PredictionPanel } from "../panels/PredictionPanel";
import { EmbeddingProvider } from "../../contexts/EmbeddingContext";
import { useState, useEffect, useCallback } from "react";
import { usePredictions } from "@/hooks/usePredictions";
import { predictionToText } from "@/lib/audioFiles";
import type { DatasetRow } from "@/lib/datasetRows";
import type { PerturbationResult, UploadedFile } from "@/types/api";

const NO_ROWS: DatasetRow[] = [];

export const MainLayout = () => {
  const [apiData, setApiData] = useState<unknown>(null);
  const [uploadedFiles, setUploadedFiles] = useState<UploadedFile[]>([]);
  const [selectedFile, setSelectedFile] = useState<UploadedFile | null>(null);
  const [model, setModel] = useState("whisper-base");
  const [dataset, setDataset] = useState("common-voice");
  const [batchInferenceStatus, setBatchInferenceStatus] = useState<'idle' | 'running' | 'done'>('idle');
  // Remembers which dataset the rows belong to: right after switching, they are still the old one's
  const [datasetRows, setDatasetRows] = useState<{ dataset: string; rows: DatasetRow[] }>({ dataset: "", rows: NO_ROWS });
  const rows = datasetRows.dataset === dataset ? datasetRows.rows : NO_ROWS;
  const [selectedEmbeddingFile, setSelectedEmbeddingFile] = useState<string | null>(null);
  const [perturbationResult, setPerturbationResult] = useState<PerturbationResult | null>(null);
  const [predictionMap, setPredictionMap] = useState<Record<string, string>>({});

  const handlePredictionUpdate = useCallback((fileId: string, prediction: string) => {
    setPredictionMap(prev => ({ ...prev, [fileId]: prediction }));
  }, []);

  const handleRowsChange = useCallback((rows: DatasetRow[], rowsDataset: string) => {
    setDatasetRows({ dataset: rowsDataset, rows });
  }, []);

  const selection = selectedFile ?? selectedEmbeddingFile;

  // A perturbation belongs to the file it was made from
  useEffect(() => {
    setPerturbationResult(null);
  }, [selection]);

  const {
    wav2vecPrediction,
    whisperPrediction,
    isLoading: isLoadingPredictions,
    error: predictionError,
    perturbedPrediction,
    isLoadingPerturbed,
  } = usePredictions({
    selection,
    model,
    dataset,
    perturbation: perturbationResult,
    onPrediction: handlePredictionUpdate,
  });

  const handleUploadSuccess = (uploadResponse: UploadedFile) => {
    setUploadedFiles(prev => [...prev, uploadResponse]);
    // The upload was already run through the selected model
    const prediction = predictionToText(uploadResponse.prediction);
    if (prediction) handlePredictionUpdate(uploadResponse.file_id, prediction);
    // Always select the newly uploaded file
    setSelectedFile(uploadResponse);
  };

  const handleFileSelection = (file: UploadedFile) => {
    setSelectedFile(file);
    // Sync embedding selection with audio dataset selection
    setSelectedEmbeddingFile(file.filename);
  };

  const handleEmbeddingSelection = (filename: string) => {
    setSelectedEmbeddingFile(filename);
    
    // Try to find and select corresponding file in audio dataset
    // First check uploaded files
    const matchingUploadedFile = uploadedFiles.find(f => f.filename === filename);
    if (matchingUploadedFile) {
      setSelectedFile(matchingUploadedFile);
      return;
    }
    
    // For dataset files, create a file-like object for the UI
    // The AudioDatasetPanel should handle highlighting the corresponding row
    const fileLike: UploadedFile = {
      file_id: filename,
      filename: filename,
      file_path: filename,
      message: "Selected from embeddings"
    };
    setSelectedFile(fileLike);
  };

  // Lists a perturbed copy next to the uploads, with its prediction
  const handlePredictionRefresh = useCallback((file: UploadedFile, prediction: string) => {
    setUploadedFiles(prev => prev.some(f => f.file_id === file.file_id) ? prev : [...prev, file]);
    handlePredictionUpdate(file.file_id, prediction);
  }, [handlePredictionUpdate]);

  const handleBatchInferenceStart = useCallback(() => {
    setBatchInferenceStatus('running');
  }, []);

  const handleBatchInferenceComplete = useCallback(() => {
    setBatchInferenceStatus('done');
  }, []);

  // Clear predictions when model or dataset changes
  useEffect(() => {
    setPredictionMap({});
    setBatchInferenceStatus('idle');
  }, [model, dataset]);

  const handleBatchInference = async (selectedModel: string, selectedDataset: string) => {
    // Don't run batch inference for legacy "custom" (uploaded files only)
    if (selectedDataset === 'custom') return;
    
    // Clear predictions when dataset/model changes to avoid showing old predictions
    setPredictionMap({});
    
    setBatchInferenceStatus('running');
    try {
      // This will be implemented by AudioDatasetPanel to run inference on all files
      // For now, just set the status to indicate batch inference is requested
      setBatchInferenceStatus('done');
    } catch (error) {
      console.error('Batch inference failed:', error);
      setBatchInferenceStatus('idle');
    }
  };
  return (
    <EmbeddingProvider>
      <div className="h-screen flex flex-col bg-background">
        {/* Top Navigation Bar */}
        <Toolbar
          apiData={apiData}
          setApiData={setApiData}
          selectedFile={selectedFile}
          uploadedFiles={uploadedFiles}
          onFileSelect={setSelectedFile}
          model={model}        // current model value
          setModel={setModel}
          dataset={dataset}
          setDataset={setDataset}
          onBatchInference={handleBatchInference}
        />

        {/* Main Content Area */}
        <div className="flex-1 overflow-hidden bg-background">
          <PanelGroup direction="horizontal" className="h-full">
            {/* Left Panel: Embeddings & Scalar Plots */}
            <Panel defaultSize={25} minSize={20}>
              <EmbeddingPanel
                model={model}
                dataset={dataset}
                rows={rows}
                predictionMap={predictionMap}
                selectedFile={selectedEmbeddingFile}
                onFileSelect={handleEmbeddingSelection}
              />
            </Panel>

            <PanelResizeHandle className="w-1 bg-border hover:bg-primary/20 transition-colors" />
            
            {/* Center Panel: Predictions */}
            <Panel defaultSize={50} minSize={30}>
              <PanelGroup direction="vertical">
                <Panel defaultSize={70} minSize={40}>
                  <PredictionPanel 
                    selectedFile={selectedFile}
                    selectedEmbeddingFile={selectedEmbeddingFile}
                    model={model}
                    dataset={dataset}
                    onPerturbationComplete={setPerturbationResult}
                    onPredictionRefresh={handlePredictionRefresh}
                  />
                </Panel>
                
                <PanelResizeHandle className="h-1 bg-border hover:bg-primary/20 transition-colors" />

                {/* Bottom Panel: Audio Dataset Table */}
                <Panel defaultSize={30} minSize={20}>
                  <AudioDatasetPanel
                    uploadedFiles={uploadedFiles}
                    selectedFile={selectedFile}
                    onFileSelect={handleFileSelection}
                    onUploadSuccess={handleUploadSuccess}
                    model={model}
                    dataset={dataset}
                    batchInferenceStatus={batchInferenceStatus}
                    onBatchInferenceStart={handleBatchInferenceStart}
                    onBatchInferenceComplete={handleBatchInferenceComplete}
                    onRowsChange={handleRowsChange}
                    onPredictionUpdate={handlePredictionUpdate}
                    predictionMap={predictionMap}
                  />
                </Panel>
              </PanelGroup>
            </Panel>

            <PanelResizeHandle className="w-1 bg-border hover:bg-primary/20 transition-colors" />
            
            {/* Right Panel: Audio Player & Label Editor */}
            <Panel defaultSize={25} minSize={20}>
              <DatapointEditorPanel 
                selectedFile={selectedFile}
                selectedEmbeddingFile={selectedEmbeddingFile}
                dataset={dataset}
                perturbationResult={perturbationResult}
                predictionMap={predictionMap}
                model={model}
                wav2vecPrediction={wav2vecPrediction}
                whisperPrediction={whisperPrediction}
                perturbedPredictions={perturbedPrediction}
                isLoadingPredictions={isLoadingPredictions}
                isLoadingPerturbed={isLoadingPerturbed}
                predictionError={predictionError}
              />
            </Panel>
          </PanelGroup>
        </div>
      </div>
    </EmbeddingProvider>
  );
};