import React, { useState, useEffect } from "react";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { HelpCircle, MessageCircleQuestion } from "lucide-react";
import { HelpTip } from "@/components/common/HelpTip";
import { UploadButton } from "@/components/audio/UploadButton";
import { ThemeMenu } from "./ThemeMenu";
import { getJson, type Schema } from '@/lib/api';
import { CustomDatasetManager } from '@/components/dataset/CustomDatasetManager';
import { builtInDatasets, datasetInfo, datasetLabel, languageName, type DatasetInfo } from "@/lib/datasets";
import { OwnModelDialog } from "@/components/models/OwnModelDialog";
import { allModels } from "@/lib/models";
import { DEFAULT_VIEW } from "@/lib/view";
import { ViewMenu } from "./ViewMenu";
import { useAssistant } from "@/contexts/AssistantContext";
import type { UploadedFile } from "@/types/api";

interface ToolbarProps {
  apiData: unknown;
  setApiData: (data: unknown) => void;
  selectedFile?: UploadedFile | null;
  uploadedFiles?: UploadedFile[];
  onFileSelect?: (file: UploadedFile) => void;
  model: string;
  setModel: (model: string) => void; // important for lifting state
  /** The user's own model can be used */
  onModelReady: (model: string) => void;
  dataset: string;
  setDataset: (dataset: string) => void;
  /** Files or labels were added to a custom dataset */
  onDatasetChanged?: (dataset: string) => void;
  /** Query string that describes what is on screen */
  viewQuery: string;
  viewNote?: string;
  onOpenView: (query: string) => void;
  onUploaded: (file: UploadedFile) => void;
  onStartTour: () => void;
}

const DatasetGroup = ({ title, datasets }: { title: string; datasets: DatasetInfo[] }) => datasets.length > 0 && (
  <SelectGroup>
    <SelectLabel className="text-xs">{title}</SelectLabel>
    {datasets.map(({ id, label, language, files }) => (
      <SelectItem key={id} value={id}>
        {label}
        <span className="ml-2 text-xs opacity-90">
          {language !== "en" && `${languageName(language)}, `}{files > 0 && `${files.toLocaleString("en")} files`}
        </span>
      </SelectItem>
    ))}
  </SelectGroup>
);

export const Toolbar = ({apiData, setApiData, selectedFile, uploadedFiles, onFileSelect, model, setModel, onModelReady, dataset, setDataset, onDatasetChanged, viewQuery, viewNote, onOpenView, onUploaded, onStartTour}: ToolbarProps) => {
  const [customDatasets, setCustomDatasets] = useState<Schema["DatasetInfo"][]>([]);

  const assistant = useAssistant();

  const info = datasetInfo(dataset);

  const fetchCustomDatasets = async () => {
    try {
      setCustomDatasets((await getJson("/upload/dataset/list")).datasets);
    } catch (err) {
      console.error('Error fetching custom datasets:', err);
    }
  };

  useEffect(() => {
    fetchCustomDatasets();
  }, []);

  const handleDatasetCreated = (datasetName: string) => {
    fetchCustomDatasets(); // Refresh the list
    setDataset(datasetName); // Automatically select the new dataset
  };

  const handleDatasetSelected = (datasetName: string) => {
    setDataset(datasetName);
  };

  return (
    <header className="flex flex-wrap items-center justify-between gap-x-5 gap-y-2 border-b border-border bg-card px-3 py-2 sm:px-5">
      <div className="flex flex-wrap items-center gap-x-5 gap-y-2">
        <h1 className="text-base font-bold leading-none text-foreground" title="Explainable Computation for Hearing Outputs">ECHO</h1>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-2" data-tour="model">
          <div className="flex items-center gap-1.5">
            <span className="text-xs font-medium">Model</span>
            <HelpTip about="the models">
              <p><b>Whisper</b> models write down what is said. Large v3 makes fewer mistakes than Base but is about 5 times slower.</p>
              <p><b>WavLM</b> and <b>Wav2Vec2</b> name the emotion in the voice. WavLM is right more often on recordings that are new to it.</p>
              <p>With <b>Own model</b> you can use one from Hugging Face.</p>
            </HelpTip>
            <Select value={model} onValueChange={setModel}>
              <SelectTrigger className="w-40 h-7 border-border text-xs" aria-label="Model">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {allModels().filter(({ own }) => !own).map(({ id, label }) => <SelectItem key={id} value={id}>{label}</SelectItem>)}
                {allModels().some(({ own }) => own) && (
                  <SelectGroup>
                    <SelectLabel className="text-xs">Your model</SelectLabel>
                    {allModels().filter(({ own }) => own).map(({ id, label }) => <SelectItem key={id} value={id}>{label}</SelectItem>)}
                  </SelectGroup>
                )}
              </SelectContent>
            </Select>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-xs font-medium">Dataset</span>
            <HelpTip about="the datasets">
              {info && (
                <>
                  <p><b>{info.label}</b>: {info.about}. {languageName(info.language)}, {info.files.toLocaleString("en")} files.</p>
                  {info.url && <p>Licence: {info.license}. <a className="underline" href={info.url} target="_blank" rel="noreferrer">Where it comes from</a></p>}
                </>
              )}
              <p>Whisper writes each dataset down in its own language.</p>
              <p>Datasets of your own are made under Manage Datasets. The README lists more to download.</p>
            </HelpTip>
            <Select value={dataset} onValueChange={setDataset}>
              <SelectTrigger className="w-48 h-7 border-border text-xs" aria-label="Dataset">
                <SelectValue><span className="truncate">{datasetLabel(dataset)}</span></SelectValue>
              </SelectTrigger>
              <SelectContent>
                <DatasetGroup title="Emotion" datasets={builtInDatasets().filter(d => d.emotions)} />
                <DatasetGroup title="Speech recognition" datasets={builtInDatasets().filter(d => !d.emotions)} />
                {customDatasets.length > 0 && (
                  <SelectGroup>
                    <SelectLabel className="text-xs">Your datasets</SelectLabel>
                    {customDatasets.map(customDataset => (
                      <SelectItem key={customDataset.formatted_name} value={customDataset.formatted_name}>
                        {customDataset.dataset_name}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                )}
              </SelectContent>
            </Select>
          </div>
        </div>

        {uploadedFiles && uploadedFiles.length > 0 && (
          <div className="flex items-center gap-1.5">
            <span className="text-xs font-medium">File</span>
            <Select
              value={selectedFile?.file_id || ""}
              onValueChange={(fileId) => {
                const file = uploadedFiles.find(f => f.file_id === fileId);
                if (file) onFileSelect?.(file);
              }}
            >
              <SelectTrigger className="w-48 h-7 border-border text-xs" aria-label="Uploaded file">
                <SelectValue placeholder="Select uploaded file" />
              </SelectTrigger>
              <SelectContent>
                {uploadedFiles.map((file) => (
                  <SelectItem key={file.file_id} value={file.file_id}>
                    {file.filename}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <OwnModelDialog model={model} onReady={onModelReady} onRemoved={() => setModel(DEFAULT_VIEW.model)} />
        <CustomDatasetManager
          onDatasetCreated={handleDatasetCreated}
          onDatasetSelected={handleDatasetSelected}
          onDatasetChanged={onDatasetChanged}
        />
        {assistant.status && (
          <Button size="sm" variant="outline" className="h-7 text-xs" data-tour="assistant" aria-expanded={assistant.isOpen} onClick={assistant.isOpen ? assistant.close : assistant.open}>
            <MessageCircleQuestion className="mr-1.5 h-3.5 w-3.5" />Ask
          </Button>
        )}
        <ViewMenu query={viewQuery} note={viewNote} onOpenView={onOpenView} />
        <UploadButton model={model} onUploaded={onUploaded} variant="default" />
        <ThemeMenu />
        <Button size="sm" variant="outline" className="w-7 px-0" aria-label="Take the tour" title="Take the tour" onClick={onStartTour}>
          <HelpCircle />
        </Button>
      </div>
    </header>
  );
};
