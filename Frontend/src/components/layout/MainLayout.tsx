import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import { Toolbar } from "./Toolbar";
import { EmbeddingPanel } from "../panels/EmbeddingPanel";
import { AudioDatasetPanel } from "../panels/AudioDatasetPanel";
import { DatapointEditorPanel } from "../panels/DatapointEditorPanel";
import { PredictionPanel } from "../panels/PredictionPanel";
import { EmbeddingProvider } from "../../contexts/EmbeddingContext";
import { useState, useEffect, useCallback, useMemo } from "react";
import { useEvaluation } from "@/hooks/useEvaluation";
import { usePredictions } from "@/hooks/usePredictions";
import { useWords } from "@/hooks/useWords";
import { isUploadedFile, predictionToText } from "@/lib/audioFiles";
import { errorsByFile } from "@/lib/evaluation";
import { allModels } from "@/lib/models";
import { parseView, viewQuery } from "@/lib/view";
import { rowFilename, type DatasetRow } from "@/lib/datasetRows";
import type { PerturbationResult, UploadedFile } from "@/types/api";

const NO_ROWS: DatasetRow[] = [];

const readView = (query: string) => parseView(query, allModels().map(model => model.id));

/** A file of a dataset, in the shape that uploads have. */
const datasetFile = (filename: string, from: string): UploadedFile =>
  ({ file_id: filename, filename, file_path: filename, message: `Selected from ${from}` });

export const MainLayout = () => {
  const [initialView] = useState(() => readView(window.location.search));
  const [apiData, setApiData] = useState<unknown>(null);
  const [uploadedFiles, setUploadedFiles] = useState<UploadedFile[]>([]);
  const [selectedFile, setSelectedFile] = useState<UploadedFile | null>(
    () => (initialView.file ? datasetFile(initialView.file, "a link") : null));
  const [model, setModel] = useState(initialView.model);
  const [dataset, setDataset] = useState(initialView.dataset);
  const [tab, setTab] = useState(initialView.tab);
  const [batchInferenceStatus, setBatchInferenceStatus] = useState<'idle' | 'running' | 'done'>('idle');
  // Remembers which dataset the rows belong to: right after switching, they are still the old one's
  const [datasetRows, setDatasetRows] = useState<{ dataset: string; rows: DatasetRow[] }>({ dataset: "", rows: NO_ROWS });
  const rows = datasetRows.dataset === dataset ? datasetRows.rows : NO_ROWS;
  const [selectedEmbeddingFile, setSelectedEmbeddingFile] = useState<string | null>(initialView.file ?? null);
  const [perturbationResult, setPerturbationResult] = useState<PerturbationResult | null>(null);
  const [predictionMap, setPredictionMap] = useState<Record<string, string>>({});

  const handlePredictionUpdate = useCallback((fileId: string, prediction: string) => {
    setPredictionMap(prev => ({ ...prev, [fileId]: prediction }));
  }, []);

  const handleRowsChange = useCallback((rows: DatasetRow[], rowsDataset: string) => {
    setDatasetRows({ dataset: rowsDataset, rows });
  }, []);

  const selection = selectedFile ?? selectedEmbeddingFile;

  // The chosen word belongs to one transcript: that of a model for a file
  const selectedName = selectedFile?.file_id ?? selectedEmbeddingFile;
  const transcriptKey = JSON.stringify([model, dataset, selectedName]);
  const [chosenWord, setChosenWord] = useState<{ index: number | null; of: string }>(
    () => ({ index: initialView.word ?? null, of: transcriptKey }));
  const wordIndex = chosenWord.of === transcriptKey ? chosenWord.index : null;
  const handleWordChange = useCallback((index: number | null) => setChosenWord({ index, of: transcriptKey }), [transcriptKey]);
  const words = useWords(selection, model, dataset);
  const [playRequest, setPlayRequest] = useState<{ start: number; end: number; id: number } | null>(null);
  const handlePlay = useCallback((start: number, end: number) => {
    setPlayRequest(before => ({ start, end, id: (before?.id ?? 0) + 1 }));
  }, []);

  // Results are read again now and then while predictions come in, and when labels change
  const [datasetVersion, setDatasetVersion] = useState(0);
  const { evaluation, error: evaluationError } = useEvaluation(
    model, dataset, `${batchInferenceStatus} ${Math.floor(Object.keys(predictionMap).length / 25)} ${datasetVersion}`);
  const errors = useMemo(() => errorsByFile(evaluation), [evaluation]);
  const selectedRow = selectedFile && rows.find(row => rowFilename(row) === selectedFile.filename);
  const selectedSampleRate = Number(selectedRow?.sample_rate) || undefined;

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
    
    // AudioDatasetPanel highlights the corresponding row
    setSelectedFile(datasetFile(filename, "embeddings"));
  };

  const handleDatasetFileSelection = (filename: string) => {
    setSelectedEmbeddingFile(filename);
    setSelectedFile(datasetFile(filename, "results"));
  };

  // A file of one dataset doesn't exist in another; uploads stay selected
  const handleDatasetChange = (next: string) => {
    if (next === dataset) return;
    setDataset(next);
    if (selectedFile && isUploadedFile(selectedFile)) return;
    setSelectedFile(null);
    setSelectedEmbeddingFile(null);
  };

  // The address always describes what is on screen, so it can be copied or reloaded
  const isUpload = !!selectedFile && isUploadedFile(selectedFile);
  const query = viewQuery({
    model, dataset, tab,
    file: isUpload ? undefined : selectedFile?.filename ?? selectedEmbeddingFile ?? undefined,
    word: wordIndex ?? undefined,
  });
  useEffect(() => {
    window.history.replaceState(window.history.state, "", query);
  }, [query]);

  const openView = (savedQuery: string) => {
    const view = readView(savedQuery);
    setModel(view.model);
    setDataset(view.dataset);
    setTab(view.tab);
    setSelectedFile(view.file ? datasetFile(view.file, "a saved view") : null);
    setSelectedEmbeddingFile(view.file ?? null);
    setChosenWord({ index: view.word ?? null, of: JSON.stringify([view.model, view.dataset, view.file ?? null]) });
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
          setDataset={handleDatasetChange}
          onDatasetChanged={name => { if (name === dataset) setDatasetVersion(version => version + 1); }}
          viewQuery={query}
          viewNote={isUpload ? "The selected file is an upload, which only this browser can open, so the link leaves it out."
            : dataset.startsWith("custom:") ? "This dataset is your own: the link only works in this browser." : undefined}
          onOpenView={openView}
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
                errors={errors}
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
                    rows={rows}
                    tab={tab}
                    onTabChange={setTab}
                    words={words}
                    wordIndex={wordIndex}
                    onWordChange={handleWordChange}
                    onPlay={handlePlay}
                    prediction={{ wav2vecPrediction, whisperPrediction, isLoading: isLoadingPredictions, error: predictionError }}
                    evaluation={evaluation}
                    evaluationError={evaluationError}
                    onDatasetFileSelect={handleDatasetFileSelection}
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
                    errors={errors}
                    reloadKey={datasetVersion}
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
                datasetSampleRate={selectedSampleRate}
                perturbationResult={perturbationResult}
                predictionMap={predictionMap}
                model={model}
                wav2vecPrediction={wav2vecPrediction}
                whisperPrediction={whisperPrediction}
                perturbedPredictions={perturbedPrediction}
                isLoadingPredictions={isLoadingPredictions}
                isLoadingPerturbed={isLoadingPerturbed}
                predictionError={predictionError}
                playRequest={playRequest}
              />
            </Panel>
          </PanelGroup>
        </div>
      </div>
    </EmbeddingProvider>
  );
};