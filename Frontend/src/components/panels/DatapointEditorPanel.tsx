import { useState, useRef, useEffect } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import { Tooltip, TooltipContent, TooltipTrigger, TooltipProvider } from "@/components/ui/tooltip";
import { AudioPlayer } from "../audio/AudioPlayer";
import { WaveformViewer } from "../audio/WaveformViewer";
import { PredictionDisplay } from "../predictions/PredictionDisplay";
import { Play, Pause, RotateCcw, Trash2, Plus, HelpCircle } from "lucide-react";
import WaveSurfer from "wavesurfer.js";
import { audioUrl as audioUrlFor, uploadUrl } from "@/lib/audioFiles";
import type { PerturbationResult, UploadedFile, Wav2Vec2Prediction, WhisperPrediction } from "@/types/api";

interface DatapointEditorPanelProps {
  selectedFile?: UploadedFile | null;
  selectedEmbeddingFile?: string | null;
  dataset?: string;
  /** Sample rate of the selected dataset file; uploads carry their own */
  datasetSampleRate?: number;
  perturbationResult?: PerturbationResult | null;
  predictionMap?: Record<string, string>;
  model?: string;
  wav2vecPrediction?: Wav2Vec2Prediction | null;
  whisperPrediction?: WhisperPrediction | null;
  perturbedPredictions?: Wav2Vec2Prediction | WhisperPrediction | null;
  isLoadingPredictions?: boolean;
  isLoadingPerturbed?: boolean;
  predictionError?: string | null;
  /** Part of the clip to play; `id` differs for every request, so the same part can be played again */
  playRequest?: { start: number; end: number; id: number } | null;
}

export const DatapointEditorPanel = ({ 
  selectedFile, 
  selectedEmbeddingFile,
  dataset = "custom", 
  datasetSampleRate,
  perturbationResult, 
  predictionMap,
  model,
  wav2vecPrediction,
  whisperPrediction,
  perturbedPredictions,
  isLoadingPredictions,
  isLoadingPerturbed,
  predictionError,
  playRequest,
}: DatapointEditorPanelProps) => {
  const [selectedLabel, setSelectedLabel] = useState<string>("neutral");
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [duration, setDuration] = useState(0);
  const [showPerturbed, setShowPerturbed] = useState(false);
  const wavesurferRef = useRef<WaveSurfer | null>(null);
  const showPerturbedRef = useRef(showPerturbed);
  showPerturbedRef.current = showPerturbed;
  // Waits here while the audio is still loading
  const pendingPlay = useRef<{ start: number; end: number } | null>(null);
  const playPending = () => {
    const wavesurfer = wavesurferRef.current;
    if (!pendingPlay.current || !wavesurfer?.getDuration()) return;
    const { start, end } = pendingPlay.current;
    pendingPlay.current = null;
    wavesurfer.play(start, end).catch(err => console.error("Could not play the word:", err));
  };

  const audioUrl = showPerturbed && perturbationResult?.success
    ? uploadUrl(perturbationResult.filename)
    : audioUrlFor(selectedFile, dataset);

  // Get current file info (original or perturbed) with better data handling
  const currentFileInfo = (() => {
    if (showPerturbed && perturbationResult?.success) {
      return {
        filename: perturbationResult.filename,
        duration: perturbationResult.duration_ms / 1000,
        sample_rate: perturbationResult.sample_rate,
        size: undefined
      };
    }
    
    // For original file, try to get the most accurate data
    if (selectedFile) {
      return {
        filename: selectedFile.filename,
        duration: selectedFile.duration || undefined,
        sample_rate: selectedFile.sample_rate || datasetSampleRate,
        size: selectedFile.size || undefined
      };
    }
    
    return null;
  })();

  // Add a state to track audio metadata from wavesurfer
  const [audioMetadata, setAudioMetadata] = useState<{
    duration?: number;
  }>({});

  // Without a perturbed copy there is only the original to show
  useEffect(() => {
    if (!perturbationResult) setShowPerturbed(false);
  }, [perturbationResult]);

  // Reset playback when other audio is loaded; the waveform then reports its metadata again
  useEffect(() => {
    setIsPlaying(false);
    setCurrentTime(0);
    setDuration(0);
    setAudioMetadata({}); // Reset metadata when file changes
    
    // Reset wavesurfer instance if it exists
    if (wavesurferRef.current) {
      wavesurferRef.current.stop();
    }
  }, [audioUrl]);

  // Times are those of the original clip, so that is what plays
  useEffect(() => {
    if (!playRequest) return;
    setShowPerturbed(false);
    pendingPlay.current = playRequest;
    if (!showPerturbedRef.current) playPending();
  }, [playRequest]);

  return (
    <TooltipProvider>
      <div className="h-full bg-panel-background border-l border-border flex flex-col">
        <div className="bg-panel-header p-3 border-b border-border">
          <h3 className="font-semibold text-sm text-foreground flex items-center gap-1.5">
            Datapoint Editor
            <Tooltip>
              <TooltipTrigger>
                <HelpCircle className="h-3 w-3 text-muted-foreground hover:text-primary cursor-help transition-colors" />
              </TooltipTrigger>
              <TooltipContent>
                Edit and analyze individual audio samples with predictions and perturbations
              </TooltipContent>
            </Tooltip>
          </h3>
        </div>

      <div className="flex-1 p-3 overflow-auto space-y-3">
        {/* Sample Info - Top */}
        <Card>
          <CardHeader className="bg-panel-header">
            <div className="flex items-center justify-between">
              <CardTitle className="text-xs flex items-center gap-1.5">
                Sample Info
                <Tooltip>
                  <TooltipTrigger>
                    <HelpCircle className="h-3 w-3 text-muted-foreground hover:text-primary cursor-help transition-colors" />
                  </TooltipTrigger>
                  <TooltipContent>
                    Detailed information about the selected audio sample
                  </TooltipContent>
                </Tooltip>
              </CardTitle>
              {perturbationResult?.success && (
                <div className="flex items-center gap-0.5 p-0.5 bg-muted border border-border rounded-md">
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <Button
                        variant={!showPerturbed ? "default" : "ghost"}
                        size="sm"
                        onClick={() => setShowPerturbed(false)}
                        className={`text-[10px] h-6 px-2.5 transition-all ${
                          !showPerturbed
                            ? 'bg-primary hover:bg-primary-hover text-primary-foreground shadow-aws-sm'
                            : 'text-muted-foreground hover:bg-background'
                        }`}
                      >
                        Original
                      </Button>
                    </TooltipTrigger>
                    <TooltipContent>
                      View the original unmodified audio file
                    </TooltipContent>
                  </Tooltip>
                  <Tooltip>
                    <TooltipTrigger asChild>
                      <Button
                        variant={showPerturbed ? "default" : "ghost"}
                        size="sm"
                        onClick={() => setShowPerturbed(true)}
                        className={`text-[10px] h-6 px-2.5 transition-all ${
                          showPerturbed
                            ? 'bg-primary hover:bg-primary-hover text-primary-foreground shadow-aws-sm'
                            : 'text-muted-foreground hover:bg-background'
                        }`}
                      >
                        Perturbed
                      </Button>
                    </TooltipTrigger>
                    <TooltipContent className="font-normal">
                      View the modified audio file with applied perturbations
                    </TooltipContent>
                  </Tooltip>
                </div>
              )}
            </div>
          </CardHeader>
          <CardContent className="space-y-1.5">
            <div className="text-xs-tight">
              <span className="text-gray-500">File:</span>
              <span className="ml-2 font-mono text-gray-700">{currentFileInfo?.filename || "No file selected"}</span>
              {showPerturbed && (
                <Badge variant="secondary" className="ml-2 text-[9px] bg-blue-100 text-blue-700 border-blue-200">P</Badge>
              )}
            </div>
            <div className="text-xs-tight">
              <span className="text-gray-500">Duration:</span>
              <span className="ml-2 text-gray-700">
                {currentFileInfo?.duration 
                  ? `${currentFileInfo.duration.toFixed(1)}s` 
                  : currentFileInfo && audioMetadata.duration
                  ? `${audioMetadata.duration.toFixed(1)}s` 
                  : currentFileInfo ? "Loading..." : "–"}
              </span>
            </div>
            <div className="text-xs-tight">
              <span className="text-gray-500">Sample Rate:</span>
              <span className="ml-2 text-gray-700">
                {currentFileInfo?.sample_rate 
                  ? `${(currentFileInfo.sample_rate / 1000).toFixed(1)}kHz` 
                  : "–"}
              </span>
            </div>
            {currentFileInfo?.size && (
              <div className="text-xs-tight">
                <span className="text-gray-500">Size:</span>
                <span className="ml-2 text-gray-700">{(currentFileInfo.size / 1024 / 1024).toFixed(2)} MB</span>
              </div>
            )}
            {showPerturbed && perturbationResult?.applied_perturbations && (
              <div className="text-xs-tight">
                <span className="text-gray-500">Applied:</span>
                <div className="ml-2 mt-1 space-y-1">
                  {perturbationResult.applied_perturbations.map((pert, idx) => (
                    <Badge key={idx} variant="outline" className="text-[9px] mr-1 border-blue-300 text-blue-700">
                      {pert.type.replace('_', ' ')}
                    </Badge>
                  ))}
                </div>
              </div>
            )}
            {showPerturbed && perturbationResult?.filename && predictionMap && (
              <div className="text-xs-tight mt-2">
                <span className="text-gray-500">Perturbed Prediction:</span>
                <div className="ml-2 mt-1">
                  <Badge variant="secondary" className="text-[10px] bg-blue-100 text-blue-700 border-blue-200">
                    {predictionMap[perturbationResult.filename] || "Loading..."}
                  </Badge>
                </div>
              </div>
            )}
          </CardContent>
        </Card>

        {/* Predictions Section - Middle */}
        <PredictionDisplay
          selectedFile={selectedFile}
          selectedEmbeddingFile={selectedEmbeddingFile}
          model={model}
          wav2vecPrediction={wav2vecPrediction}
          whisperPrediction={whisperPrediction}
          perturbedPredictions={perturbedPredictions}
          isLoading={isLoadingPredictions}
          isLoadingPerturbed={isLoadingPerturbed}
          error={predictionError}
          showPerturbed={showPerturbed}
        />

        {/* Audio Player & Waveform - Bottom */}
        <Card>
          <CardHeader className="bg-panel-header">
            <CardTitle className="text-xs flex items-center gap-1.5">
              Audio Playback
              <Tooltip>
                <TooltipTrigger>
                  <HelpCircle className="h-3 w-3 text-muted-foreground hover:text-primary cursor-help transition-colors" />
                </TooltipTrigger>
                <TooltipContent>
                  Interactive audio player with waveform visualization
                </TooltipContent>
              </Tooltip>
            </CardTitle>
          </CardHeader>
          <CardContent className="space-y-2.5">
            <WaveformViewer 
              audioUrl={audioUrl}
              isPlaying={isPlaying}
              onPlayingChange={setIsPlaying}
              onReady={(wavesurfer) => {
      
                wavesurferRef.current = wavesurfer;
                const duration = wavesurfer.getDuration();
                setDuration(duration);
                
                // Update metadata state for file info display
                setAudioMetadata({
                  duration: duration
                });
                playPending();
              }}
              onProgress={(time, dur) => {
                setCurrentTime(time);
                setDuration(dur);
                
                // Update duration in metadata if not already set
                if (!audioMetadata.duration && dur > 0) {
                  setAudioMetadata(prev => ({ ...prev, duration: dur }));
                }
              }}
            />
            <AudioPlayer 
              isPlaying={isPlaying}
              onPlayPause={() => setIsPlaying(!isPlaying)}
              currentTime={currentTime}
              duration={duration}
              onSeek={(time) => {
                if (wavesurferRef.current) {
                  wavesurferRef.current.seekTo(time / duration);
                }
              }}
              onVolumeChange={(volume) => {
                if (wavesurferRef.current) {
                  wavesurferRef.current.setVolume(volume);
                }
              }}
            />
          </CardContent>
        </Card>
      </div>
    </div>
    </TooltipProvider>
  );
};