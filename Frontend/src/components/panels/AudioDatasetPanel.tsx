import { useState, useRef, useEffect, useCallback } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Tooltip, TooltipContent, TooltipTrigger, TooltipProvider } from "@/components/ui/tooltip";
import { Download, Upload, Search, RefreshCw, HelpCircle } from "lucide-react";
import { AudioUploader } from "../audio/AudioUploader";
import { AudioDataTable, type InferenceStatus } from "../audio/AudioDataTable";
import { toast } from "sonner";
import { API_BASE, errorMessage, postJson, uploadAudio } from "@/lib/api";
import { isAudioFile, predictionToText } from "@/lib/audioFiles";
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
  const fileInputRef = useRef<HTMLInputElement>(null);
  // Rows are kept with their dataset, so the old rows are never used with a newly chosen one
  const [metadata, setMetadata] = useState<{ dataset: string; rows: DatasetRow[] }>({ dataset: "", rows: NO_ROWS });
  const datasetMetadata = metadata.dataset === dataset ? metadata.rows : NO_ROWS;
  const [inferenceStatus, setInferenceStatus] = useState<Record<string, InferenceStatus>>({});

  // Batch inference state
  const [currentInferenceIndex, setCurrentInferenceIndex] = useState(0);
  const [batchInferenceQueue, setBatchInferenceQueue] = useState<DatasetRow[]>([]);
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
    if (batchInferenceQueue.length === 0) return;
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
  }, [batchInferenceQueue, currentInferenceIndex, model, dataset, onPredictionUpdate, onBatchInferenceComplete]);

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

  const handleUploadClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileSelect = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const input = event.target;
    for (const file of Array.from(input.files ?? [])) {
      if (!isAudioFile(file)) {
        toast.error(`Invalid file type: ${file.name}. Supported formats: WAV, MP3, M4A, FLAC`);
        continue;
      }
      try {
        const uploaded = await uploadAudio(file, model ?? "whisper-base");
        toast.success(`Uploaded: ${file.name}`);
        onUploadSuccess?.(uploaded);
      } catch (error) {
        console.error('Upload error:', error);
        toast.error(`Failed to upload ${file.name}: ${error instanceof Error ? error.message : 'Unknown error'}`);
      }
    }
    // Lets the same file be chosen again
    input.value = '';
  };

  return (
    <TooltipProvider>
      <div className="h-full bg-panel-background flex flex-col">
        <div className="bg-panel-header p-3 border-b border-border">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-1.5">
              <h3 className="font-semibold text-foreground text-sm">Audio Dataset</h3>
              <Tooltip>
                <TooltipTrigger asChild>
                  <HelpCircle className="h-3 w-3 text-muted-foreground hover:text-primary cursor-help transition-colors" />
                </TooltipTrigger>
                <TooltipContent className="text-xs space-y-1">
                  <p>Browse and manage audio files in your selected dataset.</p>
                  <p>Upload new files or select from existing datasets.</p>
                </TooltipContent>
              </Tooltip>
            </div>
            <div className="flex items-center gap-1.5">
              <Badge variant="outline" className="text-[10px] bg-muted">
                {uploadedFiles.length} uploaded
              </Badge>
              {batchInferenceStatus === 'running' && batchInferenceQueue.length > 0 && (
                <Badge variant="outline" className="text-[10px] bg-primary/10 text-primary border-primary/20">
                  Inferencing... {currentInferenceIndex}/{batchInferenceQueue.length}
                </Badge>
              )}
              {(batchInferenceStatus === 'done' || isInferenceComplete) && (
                <Badge variant="outline" className="text-[10px] bg-primary text-primary-foreground border-primary">
                  ✓ Inference Complete
                </Badge>
              )}
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button size="sm" variant="secondary" className="h-7 text-xs" onClick={handleUploadClick}>
                    <Upload className="h-3 w-3 mr-1" />
                    Upload
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>Upload audio files (.wav, .mp3, .m4a, .flac)</p>
                </TooltipContent>
              </Tooltip>
              <MicrophoneRecorder model={model ?? "whisper-base"} onRecorded={onUploadSuccess} />
              <Button size="sm" variant="secondary" className="h-7 text-xs" onClick={exportTable}
                disabled={datasetMetadata.length + uploadedFiles.length === 0} title="Save the table as a CSV file">
                <Download className="h-3 w-3 mr-1" />
                CSV
              </Button>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button size="sm" variant="secondary" className="h-7 w-7 p-0" onClick={handleReloadDataset} title="Reload dataset">
                    <RefreshCw className="h-3 w-3" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>
                  <p>Reload dataset metadata and refresh the file list</p>
                </TooltipContent>
              </Tooltip>
            <input
              ref={fileInputRef}
              type="file"
              accept="audio/*,.flac,.wav,.mp3,.m4a"
              multiple
              onChange={handleFileSelect}
              className="hidden"
            />
          </div>
        </div>
        
        {/* Search bar */}
        <div className="px-3 pt-2.5 pb-1 flex items-center gap-2">
          <div className="relative flex-1 border border-gray-200 rounded-lg px-2 py-1">
            <Search className="absolute left-3 top-1/2 transform -translate-y-1/2 h-3 w-3 text-muted-foreground" />
            <Tooltip>
              <TooltipTrigger asChild>
                <Input
                  placeholder="Search audio files..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="pl-9 h-6 text-xs bg-transparent border-0 focus:ring-0 rounded-md"
                />
              </TooltipTrigger>
              <TooltipContent>
                <p>Search by filename or any metadata field</p>
              </TooltipContent>
            </Tooltip>
          </div>
          {hasResults && (
            <Button size="sm" variant={onlyErrors ? "default" : "outline"} className="h-7 text-xs shrink-0" aria-pressed={onlyErrors} onClick={() => setOnlyErrors(!onlyErrors)}>
              Only errors ({wrongCount})
            </Button>
          )}
        </div>
      </div>
      
      <div className="flex-1 overflow-hidden px-3 pb-3">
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
      
      {/* Upload overlay */}
      <AudioUploader onUploadSuccess={onUploadSuccess} model={model ?? undefined} />
    </div>
    </TooltipProvider>
  );
};
