import { useState, useEffect, useCallback } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Check, Download, Play, RefreshCw, Search } from "lucide-react";
import { HelpTip } from "@/components/common/HelpTip";
import { JobStatus } from "@/components/common/JobStatus";
import { Progress } from "@/components/ui/progress";
import { UploadButton } from "../audio/UploadButton";
import { AudioDataTable, type InferenceStatus } from "../audio/AudioDataTable";
import { toast } from "sonner";
import { API_BASE, errorMessage, postJson } from "@/lib/api";
import { predictionToText } from "@/lib/audioFiles";
import { referenceColumns, rowFilename, rowId, rowValue, type DatasetRow } from "@/lib/datasetRows";
import { downloadCsv } from "@/lib/exports";
import { isTranscription } from "@/lib/models";
import { MicrophoneRecorder } from "../audio/MicrophoneRecorder";
import type { UploadedFile } from "@/types/api";

interface AudioDatasetPanelProps {
  model: string | null;
  /** Dataset chosen in the toolbar; "custom" means uploaded files only. */
  dataset: string;
  uploadedFiles?: UploadedFile[];
  selectedFile?: UploadedFile | null;
  onFileSelect?: (file: UploadedFile) => void;
  onUploadSuccess?: (uploadResponse: UploadedFile) => void;
  batchInferenceStatus?: 'idle' | 'running' | 'done';
  onBatchInferenceStart?: () => void;
  onBatchInferenceComplete?: () => void;
  onRowsChange?: (rows: DatasetRow[], dataset: string) => void;
  onPredictionUpdate?: (fileId: string, prediction: string) => void;
  predictionMap?: Record<string, string>;
  /** Per file name, how wrong the prediction is (0 = right) */
  errors?: Record<string, number>;
  /** Raising this loads the rows again, e.g. after labels were added */
  reloadKey?: number;
}

interface BatchCheckResponse {
  cached_results: Record<string, unknown>;
  missing_files: string[];
}

const NO_ROWS: DatasetRow[] = [];
const NO_UPLOADS: UploadedFile[] = [];
const NO_PREDICTIONS: Record<string, string> = {};
const NO_ERRORS: Record<string, number> = {};

async function fetchMetadata(dataset: string, signal?: AbortSignal): Promise<DatasetRow[]> {
  const response = await fetch(`${API_BASE}/${encodeURIComponent(dataset)}/metadata`, { signal, credentials: 'include' });
  if (!response.ok) throw new Error(await errorMessage(response));
  const rows = await response.json();
  return Array.isArray(rows) ? rows : [];
}

export const AudioDatasetPanel = ({
  model,
  dataset,
  uploadedFiles = NO_UPLOADS,
  selectedFile,
  onFileSelect,
  onUploadSuccess,
  batchInferenceStatus,
  onBatchInferenceStart,
  onBatchInferenceComplete,
  onRowsChange,
  onPredictionUpdate,
  predictionMap = NO_PREDICTIONS,
  errors = NO_ERRORS,
  reloadKey = 0,
}: AudioDatasetPanelProps) => {
  const [selectedRow, setSelectedRow] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [wantsOnlyErrors, setOnlyErrors] = useState(false);
  const wrongCount = Object.values(errors).filter(error => error > 0).length;
  const hasResults = Object.keys(errors).length > 0;
  const onlyErrors = wantsOnlyErrors && hasResults;
  // Rows are kept with their dataset, so the old rows are never used with a newly chosen one
  const [metadata, setMetadata] = useState<{ dataset: string; rows: DatasetRow[] }>({ dataset: "", rows: NO_ROWS });
  const datasetMetadata = metadata.dataset === dataset ? metadata.rows : NO_ROWS;
  const [inferenceStatus, setInferenceStatus] = useState<Record<string, InferenceStatus>>({});

  // Batch inference state
  const [currentInferenceIndex, setCurrentInferenceIndex] = useState(0);
  const [batchInferenceQueue, setBatchInferenceQueue] = useState<DatasetRow[]>([]);
  const [isPaused, setIsPaused] = useState(false);
  const [isInferenceComplete, setIsInferenceComplete] = useState(false);

  // Follow selections made elsewhere (e.g. in the embedding plot)
  useEffect(() => {
    if (!selectedFile) return;
    if (uploadedFiles.some(f => f.file_id === selectedFile.file_id)) {
      setSelectedRow(selectedFile.file_id);
      return;
    }
    const row = datasetMetadata.find(row => rowFilename(row) === selectedFile.filename);
    if (row) setSelectedRow(rowId(row));
  }, [selectedFile, uploadedFiles, datasetMetadata]);

  // Selecting a row only shows and plays the file; the layout fetches its prediction
  const handleRowSelect = useCallback((id: string) => {
    setSelectedRow(id);

    const uploadedFile = uploadedFiles.find(f => f.file_id === id);
    if (uploadedFile) {
      onFileSelect?.(uploadedFile);
      return;
    }

    const row = datasetMetadata.find(row => rowId(row) === id);
    if (!row) return;
    const filename = rowFilename(row);
    onFileSelect?.({
      file_id: id,
      filename,
      file_path: filename,
      message: "Selected from dataset",
    });
  }, [datasetMetadata, uploadedFiles, onFileSelect]);

  const loadMetadata = useCallback(async (signal?: AbortSignal) => {
    const rows = await fetchMetadata(dataset, signal);
    if (signal?.aborted) return;
    setMetadata({ dataset, rows });
    onRowsChange?.(rows, dataset);
  }, [dataset, onRowsChange]);

  useEffect(() => {
    if (dataset === "custom") return; // Uploaded files only: there is no metadata to load
    const controller = new AbortController();
    loadMetadata(controller.signal).catch(error => {
      if (controller.signal.aborted) return;
      console.error('Failed to load dataset:', error);
      toast.error(`Failed to load dataset: ${error instanceof Error ? error.message : 'Unknown error'}`);
    });
    return () => controller.abort();
  }, [dataset, loadMetadata, reloadKey]);

  const handleReloadDataset = async () => {
    if (dataset === "custom") return;
    try {
      await loadMetadata();
      toast.success("Dataset reloaded successfully");
    } catch (error) {
      console.error('Failed to reload dataset:', error);
      toast.error("Failed to reload dataset");
    }
  };

  // For a new model or dataset, show what is cached and queue the rest
  useEffect(() => {
    setIsInferenceComplete(false);
    setCurrentInferenceIndex(0);
    setIsPaused(false);
    setBatchInferenceQueue([]);
    setInferenceStatus({});
    if (!model || datasetMetadata.length === 0) return;

    const controller = new AbortController();
    const { signal } = controller;

    const queueMissingFiles = async () => {
      let missing = datasetMetadata;
      try {
        const { cached_results } = await postJson<BatchCheckResponse>("/inferences/batch-check", {
          model,
          dataset,
          files: datasetMetadata.map(rowFilename),
        }, signal);
        if (signal.aborted) return;

        const isCached = (row: DatasetRow) => rowFilename(row) in cached_results;
        const cached = datasetMetadata.filter(isCached);
        missing = datasetMetadata.filter(row => !isCached(row));
        cached.forEach(row => onPredictionUpdate?.(rowId(row), predictionToText(cached_results[rowFilename(row)])));
        setInferenceStatus(Object.fromEntries(cached.map(row => [rowId(row), 'done' as const])));
      } catch (error) {
        if (signal.aborted) return;
        // Without the cache check, run every file: cached ones come back quickly anyway
        console.error('Failed to check cached results:', error);
      }

      if (missing.length === 0) {
        setIsInferenceComplete(true);
        onBatchInferenceComplete?.();
        return;
      }
      setBatchInferenceQueue(missing);
      onBatchInferenceStart?.();
    };
    queueMissingFiles();

    return () => controller.abort();
  }, [model, dataset, datasetMetadata, onPredictionUpdate, onBatchInferenceStart, onBatchInferenceComplete]);

  // Work through the queue one file at a time
  useEffect(() => {
    if (batchInferenceQueue.length === 0 || isPaused) return;
    if (currentInferenceIndex >= batchInferenceQueue.length) {
      setIsInferenceComplete(true);
      onBatchInferenceComplete?.();
      return;
    }

    const row = batchInferenceQueue[currentInferenceIndex];
    const id = rowId(row);
    const controller = new AbortController();
    const { signal } = controller;

    const runInference = async () => {
      setInferenceStatus(prev => ({ ...prev, [id]: 'loading' }));
      try {
        const prediction = await postJson("/inferences/run", { model, dataset, dataset_file: rowFilename(row) }, signal);
        if (signal.aborted) return;
        onPredictionUpdate?.(id, predictionToText(prediction));
        setInferenceStatus(prev => ({ ...prev, [id]: 'done' }));
      } catch (error) {
        if (signal.aborted) return;
        console.error(`Inference failed for ${id}:`, error);
        setInferenceStatus(prev => ({ ...prev, [id]: 'error' }));
      }
      setCurrentInferenceIndex(prev => prev + 1);
    };

    // The delay leaves room for the user's own requests between files
    const timeoutId = setTimeout(runInference, 100);
    return () => {
      clearTimeout(timeoutId);
      controller.abort();
    };
  }, [batchInferenceQueue, currentInferenceIndex, isPaused, model, dataset, onPredictionUpdate, onBatchInferenceComplete]);

  const pause = () => {
    setIsPaused(true);
    // The file that was being worked on starts again when it continues
    const current = batchInferenceQueue[currentInferenceIndex];
    if (current) setInferenceStatus(prev => ({ ...prev, [rowId(current)]: 'idle' }));
  };
  const isBatchUnfinished = currentInferenceIndex < batchInferenceQueue.length;

  const exportTable = () => {
    const forModel = model ?? "";
    const reference = referenceColumns(forModel);
    const transcripts = isTranscription(forModel);
    downloadCsv(`${dataset}_${forModel}.csv`,
      ["filename", "prediction", "reference", transcripts ? "word_error_rate" : "correct", "duration"],
      [
        ...uploadedFiles.map(file => [file.filename, predictionMap[file.file_id]?.trim(), "", "", file.duration]),
        ...datasetMetadata.map(row => {
          const error = errors[rowFilename(row)];
          return [rowFilename(row), predictionMap[rowId(row)]?.trim(), rowValue(row, reference),
            error === undefined || transcripts ? error : error === 0, rowValue(row, ["duration", "length"])];
        }),
      ]);
  };

  return (
    <div className="h-full bg-panel-background flex flex-col">
      <div className="bg-panel-header border-b border-border">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 pt-2.5">
          <div className="flex items-center gap-1.5">
            <h2 className="font-semibold text-foreground text-sm">Audio Dataset</h2>
            <HelpTip about="this list">
              <p>The files of the chosen dataset, with the model's prediction for each. The model works through them by itself.</p>
              <p>Click a file to look at it. Click the name of a column to sort by it.</p>
              <p>Add your own files with Upload or Record, or drop them anywhere in the window.</p>
            </HelpTip>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {uploadedFiles.length > 0 && <Badge variant="outline" className="bg-muted">{uploadedFiles.length} uploaded</Badge>}
            {!isBatchUnfinished && (batchInferenceStatus === 'done' || isInferenceComplete) && (
              <Badge variant="outline"><Check className="mr-1 h-3 w-3" />Every file predicted</Badge>
            )}
            <UploadButton model={model ?? "whisper-base"} onUploaded={onUploadSuccess} />
            <MicrophoneRecorder model={model ?? "whisper-base"} onRecorded={onUploadSuccess} />
            <Button size="sm" variant="secondary" onClick={exportTable}
              disabled={datasetMetadata.length + uploadedFiles.length === 0} title="Save the table as a CSV file">
              <Download className="h-3 w-3" />CSV
            </Button>
            <Button size="sm" variant="secondary" className="w-7 p-0" onClick={handleReloadDataset} title="Reload the list of files" aria-label="Reload the list of files">
              <RefreshCw className="h-3 w-3" />
            </Button>
          </div>
        </div>

        {isBatchUnfinished && (
          <div className="px-3 pt-2">
            {isPaused ? (
              <div className="flex items-center gap-2 rounded border border-border bg-muted/40 p-2 text-xs">
                <span className="whitespace-nowrap">Paused at {currentInferenceIndex} of {batchInferenceQueue.length} files</span>
                <Progress value={(currentInferenceIndex / batchInferenceQueue.length) * 100} className="h-1.5 flex-1" aria-label="Files predicted" />
                <Button size="sm" variant="outline" className="h-6" onClick={() => setIsPaused(false)}><Play className="h-3 w-3" />Continue</Button>
              </div>
            ) : (
              <JobStatus key={`${model} ${dataset}`} label="Predicting the files" done={currentInferenceIndex} total={batchInferenceQueue.length} cancelLabel="Pause" onCancel={pause} />
            )}
          </div>
        )}

        <div className="flex items-center gap-2 p-3 pt-2">
          <div className="relative flex-1">
            <Search className="absolute left-2.5 top-1/2 h-3 w-3 -translate-y-1/2 text-muted-foreground" aria-hidden />
            <Input
              type="search"
              placeholder="Search by file name or any other field"
              aria-label="Search the files"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="h-7 border-border bg-card pl-8 text-xs"
            />
          </div>
          {hasResults && (
            <Button size="sm" variant={onlyErrors ? "default" : "outline"} className="shrink-0" aria-pressed={onlyErrors} onClick={() => setOnlyErrors(!onlyErrors)}>
              Only errors ({wrongCount})
            </Button>
          )}
        </div>
      </div>
      
      <div className="flex-1 overflow-hidden px-3 py-3">
        <Card className="h-full rounded-lg">
          <CardContent className="p-0 h-full">
            <AudioDataTable 
              selectedRow={selectedRow}
              onRowSelect={handleRowSelect}
              searchQuery={searchQuery}
              model={model ?? ""}
              dataset={dataset}
              datasetMetadata={datasetMetadata}
              uploadedFiles={uploadedFiles}
              predictionMap={predictionMap}
              inferenceStatus={inferenceStatus}
              errors={errors}
              onlyErrors={onlyErrors}
            />
          </CardContent>
        </Card>
      </div>
    </div>
  );
};
