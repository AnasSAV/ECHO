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
import { HelpCircle } from "lucide-react";
import { HelpTip } from "@/components/common/HelpTip";
import { UploadButton } from "@/components/audio/UploadButton";
import { ThemeMenu } from "./ThemeMenu";
import { API_BASE } from '@/lib/api';
import { CustomDatasetManager } from '@/components/dataset/CustomDatasetManager';
import { BUILT_IN_DATASETS } from "@/lib/datasets";
import { allModels } from "@/lib/models";
import { ViewMenu } from "./ViewMenu";
import type { UploadedFile } from "@/types/api";

interface ToolbarProps {
  apiData: unknown;
  setApiData: (data: unknown) => void;
  selectedFile?: UploadedFile | null;
  uploadedFiles?: UploadedFile[];
  onFileSelect?: (file: UploadedFile) => void;
  model: string;
  setModel: (model: string) => void; // important for lifting state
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

interface CustomDataset {
  dataset_name: string;
  formatted_name: string;
  total_files: number;
}

export const Toolbar = ({apiData, setApiData, selectedFile, uploadedFiles, onFileSelect, model, setModel, dataset, setDataset, onDatasetChanged, viewQuery, viewNote, onOpenView, onUploaded, onStartTour}: ToolbarProps) => {
  const [customDatasets, setCustomDatasets] = useState<CustomDataset[]>([]);

  const fetchCustomDatasets = async () => {
    try {
      const response = await fetch(`${API_BASE}/upload/dataset/list`, {
        credentials: 'include'
      });
      
      if (response.ok) {
        const data = await response.json();
        setCustomDatasets(data.datasets || []);
      }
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
              <p><b>Wav2Vec2</b> and <b>HuBERT</b> models name the emotion in the voice.</p>
            </HelpTip>
            <Select value={model} onValueChange={setModel}>
              <SelectTrigger className="w-40 h-7 border-border text-xs" aria-label="Model">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {allModels().map(({ id, label }) => <SelectItem key={id} value={id}>{label}</SelectItem>)}
              </SelectContent>
            </Select>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-xs font-medium">Dataset</span>
            <HelpTip about="the datasets">
              {BUILT_IN_DATASETS.map(({ id, label, about }) => <p key={id}><b>{label}</b>: {about}</p>)}
              <p>Datasets of your own are made under Manage Datasets.</p>
            </HelpTip>
            <Select value={dataset} onValueChange={setDataset}>
              <SelectTrigger className="w-40 h-7 border-border text-xs" aria-label="Dataset">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {BUILT_IN_DATASETS.map(({ id, label }) => <SelectItem key={id} value={id}>{label}</SelectItem>)}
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
        <CustomDatasetManager
          onDatasetCreated={handleDatasetCreated}
          onDatasetSelected={handleDatasetSelected}
          onDatasetChanged={onDatasetChanged}
        />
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
