import React, { useState, useEffect } from "react";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Tooltip, TooltipContent, TooltipTrigger, TooltipProvider } from "@/components/ui/tooltip";
import { Upload, HelpCircle } from "lucide-react";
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
}

interface CustomDataset {
  dataset_name: string;
  formatted_name: string;
  total_files: number;
}

export const Toolbar = ({apiData, setApiData, selectedFile, uploadedFiles, onFileSelect, model, setModel, dataset, setDataset, onDatasetChanged, viewQuery, viewNote, onOpenView}: ToolbarProps) => {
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
    <TooltipProvider>
      <div className="h-12 bg-white border-b border-border px-5 flex items-center justify-between">
        {/* Left side: Model and Dataset selectors */}
        <div className="flex items-center gap-5">
          <div className="flex items-center gap-2.5">
            <span className="text-base font-bold text-foreground">LIT for Voice</span>
            <Badge variant="outline" className="text-[10px] bg-primary/10 text-primary border-primary/20">
              v1.0
            </Badge>
          </div>

          <div className="flex items-center gap-3">
            <div className="flex items-center gap-1.5">
              <div className="flex items-center gap-1">
                <span className="text-xs font-medium text-foreground">Model:</span>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <HelpCircle className="h-3 w-3 text-muted-foreground hover:text-primary cursor-help transition-colors" />
                  </TooltipTrigger>
                    <TooltipContent className="space-y-1">
                    <p className="text-xs">Choose the AI model for audio analysis:</p>
                    <p className="text-xs">• Whisper: Speech-to-text transcription. Large v3 makes fewer mistakes than Base but is about 5 times slower</p>
                    <p className="text-xs">• Wav2Vec2: Emotion recognition</p>
                    </TooltipContent>
                </Tooltip>
              </div>
              <Select value={model} onValueChange={setModel}>
                <SelectTrigger className="w-40 h-7 border-border text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {allModels().map(({ id, label }) => <SelectItem key={id} value={id}>{label}</SelectItem>)}
                </SelectContent>
              </Select>
            </div>

            <div className="flex items-center gap-1.5">
              <div className="flex items-center gap-1">
                <span className="text-xs font-medium text-foreground">Dataset:</span>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <HelpCircle className="h-3 w-3 text-muted-foreground hover:text-primary cursor-help transition-colors" />
                  </TooltipTrigger>
                  <TooltipContent className="space-y-1">
                    <p className="text-xs">Select the audio dataset to analyze:</p>
                    {BUILT_IN_DATASETS.map(({ id, label, about }) => (
                      <p key={id} className="text-xs">• {label}: {about}</p>
                    ))}
                    <p className="text-xs">• Custom: Your uploaded datasets</p>
                  </TooltipContent>
                </Tooltip>
              </div>
              <Select value={dataset} onValueChange={setDataset}>
              <SelectTrigger className="w-40 h-7 border-border text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {/* Built-in datasets */}
                {BUILT_IN_DATASETS.map(({ id, label }) => (
                  <SelectItem key={id} value={id}>{label}</SelectItem>
                ))}
                
                {/* Custom datasets */}
                {customDatasets.length > 0 && (
                  <>
                    <SelectItem disabled value="separator">
                      ── Custom Datasets ──
                    </SelectItem>
                    {customDatasets.map((customDataset) => (
                      <SelectItem key={customDataset.formatted_name} value={customDataset.formatted_name}>
                        {customDataset.dataset_name}
                      </SelectItem>
                    ))}
                  </>
                )}
              </SelectContent>
            </Select>
          </div>

          {uploadedFiles && uploadedFiles.length > 0 && (
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-medium text-foreground">File:</span>
              <Select
                value={selectedFile?.file_id || ""}
                onValueChange={(fileId) => {
                  const file = uploadedFiles.find(f => f.file_id === fileId);
                  if (file && onFileSelect) {
                    onFileSelect(file);
                  }
                }}
              >
                <SelectTrigger className="w-48 h-7 border-border text-xs">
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
      </div>

      {/* Right side: Action buttons */}
      <div className="flex items-center gap-2.5">
        <CustomDatasetManager
          onDatasetCreated={handleDatasetCreated}
          onDatasetSelected={handleDatasetSelected}
          onDatasetChanged={onDatasetChanged}
        />

        <ViewMenu query={viewQuery} note={viewNote} onOpenView={onOpenView} />

        <Tooltip>
          <TooltipTrigger asChild>
            <Button variant="default" size="sm" className="h-7 text-xs shadow-aws-sm">
              <Upload className="h-3.5 w-3.5 mr-1.5" />
              Upload
            </Button>
          </TooltipTrigger>
          <TooltipContent>
            <p>Upload audio files for analysis</p>
          </TooltipContent>
        </Tooltip>
      </div>
    </div>
    </TooltipProvider>
  );
};