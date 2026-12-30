import { Panel, PanelGroup, PanelResizeHandle } from "react-resizable-panels";
import { Toolbar } from "./Toolbar";
import { EmbeddingPanel } from "../panels/EmbeddingPanel";
import { AudioDatasetPanel } from "../panels/AudioDatasetPanel";
import { DatapointEditorPanel } from "../panels/DatapointEditorPanel";
import { PredictionPanel } from "../panels/PredictionPanel";
import { EmbeddingProvider } from "../../contexts/EmbeddingContext";
import { AssistantProvider } from "../../contexts/AssistantContext";
import { AssistantPanel } from "../assistant/AssistantPanel";
import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { useEvaluation } from "@/hooks/useEvaluation";
import { usePredictions } from "@/hooks/usePredictions";
import { useWords } from "@/hooks/useWords";
import { isUploadedFile, predictionToText } from "@/lib/audioFiles";
import { errorsByFile } from "@/lib/evaluation";
import { allModels, isOwn } from "@/lib/models";
import { parseView, viewQuery } from "@/lib/view";
import { rowFilename, rowId, type DatasetRow } from "@/lib/datasetRows";
import { useIsNarrow } from "@/hooks/useMediaQuery";
import { AudioUploader } from "../audio/AudioUploader";
import { Tour } from "../tour/Tour";
import { wasTourSeen } from "@/lib/tour";
import { PANELS, type PanelId } from "./panels";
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

  const handlePredictionsUpdate = useCallback((predictions: Record<string, string>) => {
    setPredictionMap(prev => ({ ...prev, ...predictions }));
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
    model, dataset, `${batchInferenceStatus} ${Math.floor(Object.keys(predictionMap).length / Math.max(25, rows.length / 40))} ${datasetVersion}`);
  const errors = useMemo(() => errorsByFile(evaluation), [evaluation]);
  const selectedRow = selectedFile && rows.find(row => rowFilename(row) === selectedFile.filename);
  const selectedSampleRate = Number(selectedRow?.sample_rate) || undefined;

  // A perturbation belongs to the file it was made from
  useEffect(() => {
    setPerturbationResult(null);
  }, [selection]);

  // The table shows the prediction as well. Files of a large dataset have none before that
  const rowsRef = useRef(rows);
  rowsRef.current = rows;
  const handleSelectionPredicted = useCallback((file: string, prediction: string) => {
    const row = rowsRef.current.find(row => rowFilename(row) === file);
    handlePredictionUpdate(row ? rowId(row) : file, prediction);
  }, [handlePredictionUpdate]);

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
    onPrediction: handleSelectionPredicted,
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

  const [isTourOpen, setIsTourOpen] = useState(() => !wasTourSeen());
  const closeTour = useCallback(() => setIsTourOpen(false), []);

  // Side by side on wide screens, one at a time on narrow ones
  const isNarrow = useIsNarrow();
  const [shownPanel, setShownPanel] = useState<PanelId>("files");
  useEffect(() => {
    // The embedding plot measures itself only when the window changes
    const frame = requestAnimationFrame(() => window.dispatchEvent(new Event("resize")));
    return () => cancelAnimationFrame(frame);
  }, [shownPanel, isNarrow]);

  // Clear predictions when model or dataset changes
  useEffect(() => {
    setPredictionMap({});
    setBatchInferenceStatus('idle');
  }, [model, dataset]);

  const panels: Record<PanelId, JSX.Element> = {
    embeddings: (
      <EmbeddingPanel
        model={model}
        dataset={dataset}
        rows={rows}
        predictionMap={predictionMap}
        errors={errors}
        selectedFile={selectedEmbeddingFile}
        onFileSelect={handleEmbeddingSelection}
      />
    ),
    analysis: (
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
    ),
    files: (
      <AudioDatasetPanel
        uploadedFiles={uploadedFiles}
        selectedFile={selectedFile}
        onFileSelect={handleFileSelection}
        onUploadSuccess={handleUploadSuccess}
        model={model}
        dataset={dataset}
        onBatchInferenceStart={handleBatchInferenceStart}
        onBatchInferenceComplete={handleBatchInferenceComplete}
        onRowsChange={handleRowsChange}
        onPredictionsUpdate={handlePredictionsUpdate}
        predictionMap={predictionMap}
        errors={errors}
        reloadKey={datasetVersion}
      />
    ),
    details: (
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
    ),
  };
  // What the assistant is told about the screen
  const viewedFile = selectedName ? selectedFile?.filename ?? selectedName : undefined;
  const uploadPath = isUpload ? selectedFile?.file_path : undefined;
  const assistantView = useMemo(() => ({ model, dataset, tab: tab ?? "timeline", file: viewedFile, file_path: uploadPath }),
    [model, dataset, tab, viewedFile, uploadPath]);
  const sideways = <PanelResizeHandle aria-label="Resize the panels" className="w-1 bg-border transition-colors hover:bg-primary/40 focus-visible:bg-primary focus-visible:outline-none" />;

  return (
    <EmbeddingProvider>
      <AssistantProvider view={assistantView}>
      <div className="flex h-screen flex-col bg-background supports-[height:100dvh]:h-dvh">
        <Toolbar
          apiData={apiData}
          setApiData={setApiData}
          selectedFile={selectedFile}
          uploadedFiles={uploadedFiles}
          onFileSelect={setSelectedFile}
          model={model}        // current model value
          setModel={setModel}
          onModelReady={id => {
            setModel(id);
            // Also when it was chosen before, but not on the server any more
            setDatasetVersion(version => version + 1);
          }}
          dataset={dataset}
          setDataset={handleDatasetChange}
          onDatasetChanged={name => { if (name === dataset) setDatasetVersion(version => version + 1); }}
          viewQuery={query}
          viewNote={isUpload ? "The selected file is an upload, which only this browser can open, so the link leaves it out."
            : isOwn(model) ? "This model is your own: the link only works in this browser."
            : dataset.startsWith("custom:") ? "This dataset is your own: the link only works in this browser." : undefined}
          onOpenView={openView}
          onUploaded={handleUploadSuccess}
          onStartTour={() => setIsTourOpen(true)}
        />

        <div className="flex min-h-0 flex-1">
        <main className="min-w-0 flex-1 overflow-hidden bg-background">
          {isNarrow ? (
            // Hidden panels stay alive: the clip keeps playing and choices are kept
            PANELS.map(({ id, label }) => (
              <section key={id} aria-label={label} data-tour={id} className={shownPanel === id ? "h-full" : "hidden"}>{panels[id]}</section>
            ))
          ) : (
            <PanelGroup direction="horizontal" className="h-full">
              <Panel defaultSize={25} minSize={20} data-tour="embeddings">{panels.embeddings}</Panel>
              {sideways}
              <Panel defaultSize={50} minSize={30}>
                <PanelGroup direction="vertical">
                  <Panel defaultSize={65} minSize={30} data-tour="analysis">{panels.analysis}</Panel>
                  <PanelResizeHandle aria-label="Resize the panels" className="h-1 bg-border transition-colors hover:bg-primary/40 focus-visible:bg-primary focus-visible:outline-none" />
                  <Panel defaultSize={35} minSize={20} data-tour="files">{panels.files}</Panel>
                </PanelGroup>
              </Panel>
              {sideways}
              <Panel defaultSize={25} minSize={20} data-tour="details">{panels.details}</Panel>
            </PanelGroup>
          )}
        </main>
        <AssistantPanel view={assistantView} onOpenView={query => {
          openView(query);
          if (isNarrow) setShownPanel("analysis");
        }} />
        </div>

        {isNarrow && (
          <nav aria-label="Panels" className="grid grid-cols-4 border-t border-border bg-card">
            {PANELS.map(({ id, label, Icon }) => (
              <button
                key={id} type="button" aria-current={shownPanel === id ? "page" : undefined} onClick={() => setShownPanel(id)}
                className={`flex flex-col items-center gap-0.5 border-t-2 py-2 text-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-ring ${shownPanel === id ? "border-primary font-semibold text-primary" : "border-transparent text-muted-foreground"}`}
              >
                <Icon className="h-4 w-4" aria-hidden />{label}
              </button>
            ))}
          </nav>
        )}
      </div>
      <AudioUploader onUploadSuccess={handleUploadSuccess} model={model} />
      <Tour isOpen={isTourOpen} onClose={closeTour} onShowPanel={setShownPanel} />
      </AssistantProvider>
    </EmbeddingProvider>
  );
};
