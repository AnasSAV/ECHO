import { useState, useEffect, useCallback, useMemo, useRef } from "react";
import { Card, CardContent } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Badge } from "@/components/ui/badge";
import { Check, Download, Play, RefreshCw, Search } from "lucide-react";
import { AskButton } from "@/components/assistant/AskButton";
import { HelpTip } from "@/components/common/HelpTip";
import { JobStatus } from "@/components/common/JobStatus";
import { Progress } from "@/components/ui/progress";
import { UploadButton } from "../audio/UploadButton";
import { AudioDataTable, type InferenceStatus } from "../audio/AudioDataTable";
import { toast } from "sonner";
import { getJson, postJson } from "@/lib/api";
import { chartAttachment } from "@/lib/assistant";
import { predictionToText } from "@/lib/audioFiles";
import { referenceColumns, rowFilename, rowId, rowValue, type DatasetRow } from "@/lib/datasetRows";
import { downloadCsv, type Table } from "@/lib/exports";
import { startJob, type JobHandle, type JobStatus as Job } from "@/lib/jobs";
import { datasetLabel, SAMPLE_SIZE } from "@/lib/datasets";
import { isTranscription, modelLabel } from "@/lib/models";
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
  onBatchInferenceStart?: () => void;
  onBatchInferenceComplete?: () => void;
  onRowsChange?: (rows: DatasetRow[], dataset: string) => void;
  /** New predictions by row id */
  onPredictionsUpdate?: (predictions: Record<string, string>) => void;
  predictionMap?: Record<string, string>;
  /** Per file name, how wrong the prediction is (0 = right) */
  errors?: Record<string, number>;
  /** Raising this loads the rows again, e.g. after labels were added */
  reloadKey?: number;
}

/** Columns that the list has anyway, and those that say nothing about a file */
const LISTED = new Set(["id", "path", "file", "filepath", "filename", "client_id", "duration", "length"]);

const NO_ROWS: DatasetRow[] = [];
const NO_UPLOADS: UploadedFile[] = [];
const NO_PREDICTIONS: Record<string, string> = {};
const NO_ERRORS: Record<string, number> = {};

function randomSample<T>(items: T[], size: number): T[] {
  const pool = [...items];
  for (let i = 0; i < size; i++) {
    const j = i + Math.floor(Math.random() * (pool.length - i));
    [pool[i], pool[j]] = [pool[j], pool[i]];
  }
  return pool.slice(0, size);
}

export const AudioDatasetPanel = ({
  model,
  dataset,
  uploadedFiles = NO_UPLOADS,
  selectedFile,
  onFileSelect,
  onUploadSuccess,
  onBatchInferenceStart,
  onBatchInferenceComplete,
  onRowsChange,
  onPredictionsUpdate,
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

  // The backend predicts the files that have no stored prediction yet, as a job
  const jobHandle = useRef<JobHandle | null>(null);
  const [job, setJob] = useState<Pick<Job, "state" | "done" | "total"> | null>(null);
  const [isInferenceComplete, setIsInferenceComplete] = useState(false);
  // Files of a large dataset without a prediction. It is up to the user how many to predict
  const [unpredicted, setUnpredicted] = useState<string[]>([]);
  const waiting = useMemo(() => {
    // A file that was selected has been predicted by itself
    const known = new Set(datasetMetadata.filter(row => rowId(row) in predictionMap).map(rowFilename));
    return unpredicted.filter(name => !known.has(name));
  }, [unpredicted, datasetMetadata, predictionMap]);
  const startRef = useRef<(files: string[]) => void>(() => {});
  // Raising this looks again for files without a prediction
  const [attempt, setAttempt] = useState(0);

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
    const rows = await getJson("/{dataset}/metadata", { params: { dataset }, signal });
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

  // For a new model or dataset, show what is known and have the rest predicted
  useEffect(() => {
    setIsInferenceComplete(false);
    setUnpredicted([]);
    setJob(null);
    setInferenceStatus({});
    if (!model || datasetMetadata.length === 0) return;

    const controller = new AbortController();
    const { signal } = controller;
    const ids = new Map(datasetMetadata.map(row => [rowFilename(row), rowId(row)]));
    const remaining = new Set(ids.keys());
    // Work on a large dataset was asked for, so it goes on when another one is looked at
    let isAskedFor = false;
    const complete = () => {
      setJob(null);
      setIsInferenceComplete(true);
      onBatchInferenceComplete?.();
    };

    const predictMissing = async () => {
      let missing = [...ids.keys()];
      try {
        const { cached_results } = await postJson("/inferences/batch-check", { model, dataset, files: missing }, signal);
        if (signal.aborted) return;
        missing = missing.filter(name => !(name in cached_results));
        Object.keys(cached_results).forEach(name => remaining.delete(name));
        onPredictionsUpdate?.(Object.fromEntries(Object.entries(cached_results).map(([name, prediction]) => [ids.get(name)!, prediction])));
        setInferenceStatus(Object.fromEntries(Object.keys(cached_results).map(name => [ids.get(name)!, 'done' as const])));
      } catch (error) {
        if (signal.aborted) return;
        // Without the check, ask for every file: known ones are done in no time
        console.error('Failed to look up the predictions:', error);
      }
      if (missing.length === 0) {
        complete();
        return;
      }

      if (missing.length <= SAMPLE_SIZE) {
        start(missing);
        return;
      }
      // Work that was started earlier may still be going on
      const unfinished = await getJson("/jobs", { signal }).catch(() => []);
      if (signal.aborted) return;
      isAskedFor = true;
      setUnpredicted(missing);
      const mine = unfinished.find(job => job.kind === "predictions" && job.model === model && job.dataset === dataset);
      if (mine) follow(mine.id, mine.total);
    };

    const start = (files: string[]) => follow({ kind: "predictions", model, dataset, files }, files.length);
    startRef.current = start;

    const follow = (work: Parameters<typeof startJob>[0], total: number) => {
      onBatchInferenceStart?.();
      jobHandle.current = startJob(work, status => {
        const news: Record<string, InferenceStatus> = {};
        const predictions: Record<string, string> = {};
        for (const { filename, prediction, error } of status.outcomes) {
          const id = ids.get(filename);
          if (id === undefined) continue;
          remaining.delete(filename);
          news[id] = error === null ? 'done' : 'error';
          if (error === null) predictions[id] = prediction ?? "";
          else console.error(`Prediction failed for ${filename}: ${error}`);
        }
        if (status.outcomes.length > 0) {
          onPredictionsUpdate?.(predictions);
          setInferenceStatus(before => ({ ...before, ...news }));
          setUnpredicted(before => before.filter(name => remaining.has(name)));
        }
        if (status.state === "done") complete();
        else setJob({ state: status.state, done: status.done, total: status.total });
      }, error => {
        console.error("Predicting the dataset failed:", error);
        toast.error(`Predicting the files failed: ${error.message}`);
        setJob(before => ({ done: 0, total, ...before, state: "cancelled" }));
      });
    };
    predictMissing();

    return () => {
      controller.abort();
      if (isAskedFor) jobHandle.current?.leave();
      else jobHandle.current?.stop();
      jobHandle.current = null;
    };
  }, [model, dataset, datasetMetadata, attempt, onPredictionsUpdate, onBatchInferenceStart, onBatchInferenceComplete]);

  // A job that another window cancelled can be started again
  const proceed = () => (job?.state === "cancelled" ? setAttempt(count => count + 1) : jobHandle.current?.resume());

  /** The list as numbers; with `details` also what the dataset says about each file */
  const listTable = (details: boolean): Table => {
    const forModel = model ?? "";
    const reference = referenceColumns(forModel);
    const transcripts = isTranscription(forModel);
    const more = details ? [...new Set(datasetMetadata.flatMap(row => Object.keys(row)))].filter(column => !LISTED.has(column) && !reference.includes(column)) : [];
    return {
      columns: ["filename", "prediction", "reference", transcripts ? "word_error_rate" : "correct", "duration", ...more],
      rows: [
        ...uploadedFiles.map(file => [file.filename, predictionMap[file.file_id]?.trim(), "", "", file.duration, ...more.map(() => "")]),
        ...datasetMetadata.map(row => {
          const error = errors[rowFilename(row)];
          return [rowFilename(row), predictionMap[rowId(row)]?.trim(), rowValue(row, reference),
            error === undefined || transcripts ? error : error === 0, rowValue(row, ["duration", "length"]), ...more.map(column => rowValue(row, [column]))];
        }),
      ],
    };
  };
  const exportTable = () => {
    const { columns, rows } = listTable(false);
    downloadCsv(`${dataset}_${model ?? ""}.csv`, columns, rows);
  };

  return (
    <div className="h-full bg-panel-background flex flex-col">
      <div className="bg-panel-header border-b border-border">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 pt-2.5">
          <div className="flex items-center gap-1.5">
            <h2 className="font-semibold text-foreground text-sm">Audio Dataset</h2>
            <HelpTip about="this list">
              <p>The files of the chosen dataset, with the model's prediction for each. The model works through them by itself; for a large dataset you choose whether it predicts all files or a random sample.</p>
              <p>Click a file to look at it. Click the name of a column to sort by it.</p>
              <p>Add your own files with Upload or Record, or drop them anywhere in the window. Only you can see them, and they are deleted a day after your last visit.</p>
            </HelpTip>
          </div>
          <div className="flex flex-wrap items-center gap-1.5">
            {uploadedFiles.length > 0 && <Badge variant="outline" className="bg-muted">{uploadedFiles.length} uploaded</Badge>}
            {!job && isInferenceComplete && waiting.length === 0 && (
              <Badge variant="outline"><Check className="mr-1 h-3 w-3" />Every file predicted</Badge>
            )}
            {datasetMetadata.length + uploadedFiles.length > 0 && (
              <AskButton title="List of files" attachment={() => chartAttachment(
                `Files of ${dataset === "custom" ? "the uploads" : datasetLabel(dataset)}`, listTable(true),
                `One row for each file, with what ${modelLabel(model ?? "")} predicted, the dataset's reference and what else the dataset says about it. ${
                  isTranscription(model ?? "") ? "A word_error_rate of 0.1 means 10%." : "“correct” is empty for files without a prediction or label."}`)} />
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

        {job && (
          <div className="px-3 pt-2">
            {job.state !== "running" ? (
              <div className="flex items-center gap-2 rounded border border-border bg-muted/40 p-2 text-xs">
                <span className="whitespace-nowrap">Paused at {job.done} of {job.total} files</span>
                <Progress value={(job.done / job.total) * 100} className="h-1.5 flex-1" aria-label="Files predicted" />
                <Button size="sm" variant="outline" className="h-6" onClick={proceed}><Play className="h-3 w-3" />Continue</Button>
              </div>
            ) : (
              <JobStatus key={`${model} ${dataset}`} label="Predicting the files" done={job.done} total={job.total} cancelLabel="Pause" onCancel={() => jobHandle.current?.pause()} />
            )}
          </div>
        )}

        {!job && waiting.length > 0 && (
          <div className="mx-3 mt-2 flex flex-wrap items-center gap-2 rounded border border-border bg-muted/40 p-2 text-xs">
            <span className="flex-1 whitespace-nowrap" role="status">
              {waiting.length.toLocaleString("en")} of {datasetMetadata.length.toLocaleString("en")} files have no prediction yet
            </span>
            {waiting.length > SAMPLE_SIZE && (
              <Button size="sm" variant="outline" className="h-6" onClick={() => startRef.current(randomSample(waiting, SAMPLE_SIZE))}>
                Predict {SAMPLE_SIZE} at random
              </Button>
            )}
            <Button size="sm" variant="outline" className="h-6" onClick={() => startRef.current(waiting)}>
              <Play className="h-3 w-3" />Predict all
            </Button>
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
