import { useState, useEffect, useMemo, useRef } from "react";
import { toast } from "sonner";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { Switch } from "@/components/ui/switch";
import { Label } from "@/components/ui/label";
import { Progress } from "@/components/ui/progress";
import { Tooltip, TooltipContent, TooltipTrigger, TooltipProvider } from "@/components/ui/tooltip";
import { EmbeddingPlot } from "../visualization/EmbeddingPlot";
import { useEmbedding } from "../../contexts/EmbeddingContext";
import { Image, RefreshCw, Eye, Box, Square, BarChart3, HelpCircle } from "lucide-react";
import { getFeatureExplanation } from "@/lib/audioFeatures";
import { isEmotion, isTranscription, modelLabel } from "@/lib/models";
import { rowFilename, type DatasetRow } from "@/lib/datasetRows";
import { coloringFor, colorOptions, defaultColor } from "@/lib/plotColors";
import { PlotLegend } from "../visualization/PlotLegend";
import { fetchAnalysis, modelAnalysisType, type Analysis, type AnalysisType } from "@/lib/analysis";

interface EmbeddingPanelProps {
  model?: string;
  dataset?: string;
  rows?: DatasetRow[];
  /** Predictions by row id */
  predictionMap?: Record<string, string>;
  /** Per file name, how wrong the prediction is (0 = right) */
  errors?: Record<string, number>;
  selectedFile?: string | null;
  onFileSelect?: (filename: string) => void;
}

const NO_FILES: string[] = [];
const NO_ROWS: DatasetRow[] = [];
const NO_PREDICTIONS: Record<string, string> = {};
const NO_ERRORS: Record<string, number> = {};

export const EmbeddingPanel = ({ model = "whisper-base", dataset = "common-voice", rows = NO_ROWS, predictionMap = NO_PREDICTIONS, errors = NO_ERRORS, selectedFile, onFileSelect }: EmbeddingPanelProps) => {
  const availableFiles = useMemo(() => rows.map(rowFilename), [rows]);
  const [reductionMethod, setReductionMethod] = useState("pca");
  const [chosenColor, setChosenColor] = useState<string | null>(null);
  const [isolatedGroup, setIsolatedGroup] = useState<string | null>(null);
  const hasResults = Object.keys(errors).length > 0;
  const colors = useMemo(() => colorOptions(rows, model, hasResults), [rows, model, hasResults]);
  // A column chosen in one dataset may not exist in the next
  const colorId = colors.some(option => option.id === chosenColor) ? chosenColor! : defaultColor(colors);
  const coloring = useMemo(
    () => coloringFor(colors.find(option => option.id === colorId), rows, predictionMap, errors, isTranscription(model)),
    [colors, colorId, rows, predictionMap, errors, model]
  );
  useEffect(() => setIsolatedGroup(null), [colorId, dataset]);
  const [is3D, setIs3D] = useState(false);
  const [selectionMode, setSelectionMode] = useState<'box' | 'lasso'>('box');
  const [chosenAnalysisType, setAnalysisType] = useState<AnalysisType>('audio-features');
  const [selectedByAngle, setSelectedByAngle] = useState<string[]>(NO_FILES);
  const [selectedPoints2D, setSelectedPoints2D] = useState<string[]>(NO_FILES);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [isLoadingAnalysis, setIsLoadingAnalysis] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const { embeddingData, isLoading, error, fetchEmbeddings, clearEmbeddings } = useEmbedding();

  // After switching models, the other model's own analysis isn't available
  const analysisType = chosenAnalysisType === 'audio-features' ? chosenAnalysisType : modelAnalysisType(model);

  const selectedFiles = is3D ? selectedByAngle : selectedPoints2D;
  const audioFrequencyAnalysis = analysis?.type === 'audio-features' ? analysis.data : null;
  const batchPrediction = analysis?.type === 'predictions' ? analysis.data : null;
  const whisperAnalysis = analysis?.type === 'common-terms' ? analysis.data : null;

  // Embeddings follow the model, the dataset and the plot settings
  useEffect(() => {
    if (availableFiles.length > 0) {
      fetchEmbeddings(model, dataset, availableFiles, reductionMethod, is3D ? 3 : 2);
    } else {
      clearEmbeddings();
    }
  }, [model, dataset, availableFiles, reductionMethod, is3D, fetchEmbeddings, clearEmbeddings]);

  // Selected points belong to the dataset they were picked in
  useEffect(() => {
    setSelectedByAngle(NO_FILES);
    setSelectedPoints2D(NO_FILES);
  }, [dataset]);

  // Analyse the selection, once it has stopped changing for a moment
  useEffect(() => {
    setAnalysis(null);
    setAnalysisError(null);
    if (selectedFiles.length === 0) {
      setIsLoadingAnalysis(false);
      return;
    }

    const controller = new AbortController();
    const { signal } = controller;
    setIsLoadingAnalysis(true);
    const timeoutId = setTimeout(async () => {
      try {
        const result = await fetchAnalysis(analysisType, selectedFiles, model, dataset, signal);
        if (!signal.aborted) setAnalysis(result);
      } catch (err) {
        if (signal.aborted) return;
        console.error("Analysis of the selection failed:", err);
        setAnalysisError(err instanceof Error ? err.message : 'Unknown error occurred');
      } finally {
        if (!signal.aborted) setIsLoadingAnalysis(false);
      }
    }, 300);

    return () => {
      clearTimeout(timeoutId);
      controller.abort();
    };
  }, [selectedFiles, analysisType, model, dataset]);

  const plotRef = useRef<HTMLDivElement>(null);
  const savePlotImage = async () => {
    const plot = plotRef.current?.querySelector<HTMLElement>(".js-plotly-plot");
    if (!plot) return;
    try {
      const { savePlot } = await import("../visualization/plotlyBundle");
      await savePlot(plot, `embeddings_${model}_${dataset}_${reductionMethod}`);
    } catch (err) {
      toast.error(`Could not save the plot: ${err instanceof Error ? err.message : err}`);
    }
  };

  const handleFetchEmbeddings = () => {
    if (availableFiles.length > 0) {
      fetchEmbeddings(model, dataset, availableFiles, reductionMethod, is3D ? 3 : 2);
    }
  };

  return (
    <TooltipProvider>
      <div className="h-full bg-white border-r border-gray-200 flex flex-col">
        <div className="panel-header p-3 border-b border-gray-200">
          <h3 className="font-bold text-sm text-gray-800 flex items-center gap-1.5">
        Audio Embeddings
        <Tooltip>
          <TooltipTrigger>
            <HelpCircle className="h-3.5 w-3.5 text-muted-foreground" />
          </TooltipTrigger>
          <TooltipContent className="font-normal">
            Visualize high-dimensional audio features in 2D/3D space
          </TooltipContent>
        </Tooltip>
          </h3>
        </div>
      
      <div className="flex-1 p-3 bg-panel-background overflow-auto">
        <div className="space-y-3">
          {/* Controls Section */}
          <div className="flex-shrink-0 space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                {embeddingData && !isLoading && (
                  <Badge variant="outline" className="text-[10px] bg-primary/10 text-primary border-primary/20">
                    {modelLabel(embeddingData.model)}
                  </Badge>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <Tooltip>
                  <TooltipTrigger asChild>
                    <div>
                      <Select value={reductionMethod} onValueChange={setReductionMethod}>
                        <SelectTrigger className="w-20 h-7 text-xs">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          <SelectItem value="pca">PCA</SelectItem>
                          <SelectItem value="umap">UMAP</SelectItem>
                          <SelectItem value="tsne">t-SNE</SelectItem>
                        </SelectContent>
                      </Select>
                    </div>
                  </TooltipTrigger>
                  <TooltipContent>
                    Choose dimensionality reduction method for visualization
                  </TooltipContent>
                </Tooltip>
                <Tooltip>
                  <TooltipTrigger asChild>
                    <Button
                      size="sm"
                      variant="secondary"
                      onClick={handleFetchEmbeddings}
                      disabled={isLoading || availableFiles.length === 0}
                      className="h-7 w-7 p-0"
                    >
                      <RefreshCw className={`h-3 w-3 ${isLoading ? 'animate-spin text-primary' : ''}`} />
                    </Button>
                  </TooltipTrigger>
                  <TooltipContent>
                    Refresh embeddings visualization
                  </TooltipContent>
                </Tooltip>
              </div>
            </div>
            
            {/* Combined Row: 3D Toggle, Selection Mode (2D only), and Analysis Type */}
            <div className="flex items-center gap-3">
              {/* 3D Toggle */}
              <div className="flex items-center gap-1.5 h-8 px-2 bg-gray-50 rounded-md border border-border">
              <Switch
                id="3d-mode"
                checked={is3D}
                onCheckedChange={setIs3D}
                disabled={isLoading}
                className={`relative inline-flex h-6 w-10 shrink-0 cursor-pointer rounded-full transition-colors duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-ring ${
                is3D ? 'bg-primary/90' : 'bg-muted/40'
                } ${isLoading ? 'opacity-60 pointer-events-none' : ''}`}
              />
              <Label htmlFor="3d-mode" className="text-[11px] flex items-center gap-1 font-medium cursor-pointer">
                {is3D ? <Box className="h-3 w-3 text-primary" /> : <Square className="h-3 w-3 text-muted-foreground" />}
                <span className={is3D ? "text-primary" : "text-muted-foreground"}>
                {is3D ? '3D' : '2D'}
                </span>
              </Label>
              </div>

              {/* Selection Mode (2D only) */}
              {!is3D && (
              <Select value={selectionMode} onValueChange={(value: 'box' | 'lasso') => setSelectionMode(value)}>
                <SelectTrigger className="w-20 h-8 text-xs border border-gray-200 rounded-md">
                <SelectValue />
                </SelectTrigger>
                <SelectContent>
                <SelectItem value="box">Box</SelectItem>
                <SelectItem value="lasso">Lasso</SelectItem>
                </SelectContent>
              </Select>
              )}

              {/* Analysis Type */}
              <Select
              value={analysisType}
              onValueChange={(value: AnalysisType) => setAnalysisType(value)}
              >
              <SelectTrigger className="flex-1 h-8 text-xs border border-gray-200 rounded-md">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {isEmotion(model) && (
                <SelectItem value="predictions">Predictions</SelectItem>
                )}
                {isTranscription(model) && (
                <SelectItem value="common-terms">Common Terms</SelectItem>
                )}
                <SelectItem value="audio-features">Audio Features</SelectItem>
              </SelectContent>
              </Select>
            </div>

            {/* Status Messages */}
            {availableFiles.length === 0 && (
              <div className="text-xs text-muted-foreground flex items-center gap-2 p-3 bg-muted/50 rounded-md border border-border">
                <div className="w-2 h-2 bg-muted-foreground rounded-full"></div>
                No files available for embedding extraction
              </div>
            )}
            {availableFiles.length > 0 && !embeddingData && !isLoading && (
              <div className="text-xs flex items-center gap-2 p-3 bg-primary/5 rounded-sm border border-primary/20">
                <div className="w-2 h-2 bg-primary rounded-full animate-pulse"></div>
                Click <RefreshCw className="inline h-3 w-3 mx-1" /> to extract embeddings from all {availableFiles.length} files
              </div>
            )}
            {isLoading && (
              <div className="text-xs text-primary flex items-center gap-2 p-3 bg-primary/5 rounded-sm border border-primary/20">
                <div className="w-2 h-2 bg-primary rounded-full animate-ping"></div>
                Processing {availableFiles.length} files... This may take a few moments.
              </div>
            )}
            {error && (
              <div className="text-xs text-destructive flex items-center gap-2 p-3 bg-destructive/5 rounded-sm border border-destructive/20">
                <div className="w-2 h-2 bg-destructive rounded-full"></div>
                {error}
              </div>
            )}
          </div>

          <div className="space-y-1">
            <div className="flex items-center gap-2 text-xs">
              <span className="text-muted-foreground shrink-0">Colour by</span>
              <Select value={colorId} onValueChange={setChosenColor}>
                <SelectTrigger className="h-7 text-xs" aria-label="Colour points by">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {colors.map(option => <SelectItem key={option.id} value={option.id}>{option.label}</SelectItem>)}
                </SelectContent>
              </Select>
              <Button size="sm" variant="outline" className="h-7 px-2 text-xs shrink-0" disabled={!embeddingData || isLoading}
                onClick={savePlotImage} title="Save the plot as a PNG image">
                <Image className="h-3 w-3 mr-1" />PNG
              </Button>
            </div>
            {coloring?.kind === "groups" && (
              <PlotLegend label={coloring.label} groups={coloring.groups} isolated={isolatedGroup} onIsolate={setIsolatedGroup} />
            )}
          </div>

          {/* Embedding Plot */}
          <div ref={plotRef} className="h-[450px] border border-border rounded-lg bg-card p-1.5 overflow-hidden">
            <EmbeddingPlot 
              selectedMethod={reductionMethod} 
              is3D={is3D}
              onPointSelect={onFileSelect}
              onAngleRangeSelect={setSelectedByAngle}
              selectedFile={selectedFile}
              selectionMode={selectionMode}
              onSelectionChange={setSelectedPoints2D}
              coloring={coloring}
              isolatedGroup={isolatedGroup}
            />
          </div>
          {embeddingData?.length_removed && (
            <p className="text-xs text-muted-foreground">
              Differences explained by clip length are removed; they would otherwise dominate this plot.
            </p>
          )}

          {/* Analysis Panel - Show when files are selected (2D or 3D) */}
          {selectedFiles.length > 0 && (
            <div className="border border-gray-200 rounded-lg bg-white">
              <Tabs defaultValue="analysis" className="w-full">
                <div className="border-b border-gray-200 px-4 py-2 bg-gray-50">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2">
                      <BarChart3 className="h-4 w-4 text-blue-600" />
                      <span className="text-sm font-medium">
                        {analysisType === 'predictions' ? 'Predictions Analysis' : 
                         analysisType === 'common-terms' ? 'Transcript Analysis' : 
                         'Audio Features Analysis'}
                      </span>
                      <Badge variant="outline" className="text-xs">
                        {selectedFiles.length} files
                      </Badge>
                    </div>
                  </div>
                </div>
                
                <TabsContent value="analysis" className="mt-0">
                  <div className="p-4 max-h-96 overflow-y-auto">
                    {isLoadingAnalysis ? (
                      <div className="text-xs-tight text-gray-600 flex items-center gap-2">
                        <div className="w-4 h-4 border-2 border-blue-600 border-t-transparent rounded-full animate-spin"></div>
                        Loading {analysisType === 'predictions' ? 'predictions' : analysisType === 'common-terms' ? 'transcripts' : 'audio features'}...
                      </div>
                    ) : analysisError ? (
                      <div className="text-xs-tight text-red-600">
                        <div className="font-medium">Error loading analysis:</div>
                        <div className="mt-1">{analysisError}</div>
                      </div>
                    ) : analysisType === 'audio-features' && audioFrequencyAnalysis ? (
                      <div className="space-y-4">
                        {/* Cache Info
                        {audioFrequencyAnalysis.cache_info && (
                          <div className="text-xs text-blue-600 bg-blue-50 p-2 rounded">
                            <div className="flex justify-between">
                              <span>Cache hits:</span>
                              <span>{audioFrequencyAnalysis.cache_info.cached_count}</span>
                            </div>
                            <div className="flex justify-between">
                              <span>New extractions:</span>
                              <span>{audioFrequencyAnalysis.cache_info.missing_count}</span>
                            </div>
                            <div className="flex justify-between font-medium">
                              <span>Hit rate:</span>
                              <span>{(audioFrequencyAnalysis.cache_info.cache_hit_rate * 100).toFixed(1)}%</span>
                            </div>
                          </div>
                        )} */}

                        {/* Summary */}
                        <div className="grid grid-cols-2 gap-4">
                          <div className="space-y-1">
                            <div className="text-sm-tight font-medium">Summary</div>
                            <div className="space-y-1">
                              <div className="text-xs-tight text-gray-500">
                                <span className="text-gray-700 font-medium">Files:</span> {audioFrequencyAnalysis.summary.total_files}
                              </div>
                              <div className="text-xs-tight text-gray-500">
                                <span className="text-gray-700 font-medium">Features:</span> {audioFrequencyAnalysis.summary.total_features_extracted}
                              </div>
                            </div>
                          </div>
                          <div className="space-y-1">
                            <div className="text-sm-tight font-medium">Audio Metrics</div>
                            <div className="space-y-1">
                              <div className="text-xs-tight text-gray-500">
                                <span className="text-gray-700 font-medium">Avg Duration:</span> {audioFrequencyAnalysis.summary.avg_duration.toFixed(1)}s
                              </div>
                              <div className="text-xs-tight text-gray-500">
                                <span className="text-gray-700 font-medium">Avg Tempo:</span> {audioFrequencyAnalysis.summary.avg_tempo.toFixed(0)} BPM
                              </div>
                            </div>
                          </div>
                        </div>

                        {/* Top Features */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium flex items-center gap-2">
                            Top 5 Most Common Features
                            <Tooltip>
                              <TooltipTrigger>
                                <HelpCircle className="h-3 w-3 text-muted-foreground" />
                              </TooltipTrigger>
                              <TooltipContent className="max-w-xs">
                                Features ranked by prevalence and stability across selected audio files
                              </TooltipContent>
                            </Tooltip>
                          </div>
                          <div className="space-y-2">
                            {audioFrequencyAnalysis.most_common_features.slice(0, 5).map((feature, index) => (
                              <div key={index} className="p-2 bg-gray-50 rounded border">
                                <div className="flex justify-between items-start">
                                  <div className="flex items-center gap-2 flex-1">
                                    <span className="font-mono text-blue-700 text-xs-tight font-medium">
                                      {feature.feature.replace(/_/g, ' ').toUpperCase()}
                                    </span>
                                    <Tooltip>
                                      <TooltipTrigger>
                                        <HelpCircle className="h-3 w-3 text-gray-400 hover:text-gray-600" />
                                      </TooltipTrigger>
                                      <TooltipContent className="max-w-sm">
                                        <div className="space-y-1">
                                          <div className="font-medium text-xs">{feature.feature.replace(/_/g, ' ')}</div>
                                          <div className="text-xs">{getFeatureExplanation(feature.feature)}</div>
                                        </div>
                                      </TooltipContent>
                                    </Tooltip>
                                  </div>
                                  <span className="text-xs-tight text-gray-600">Score: {feature.prevalence_score.toFixed(2)}</span>
                                </div>
                                <Progress 
                                  value={feature.prevalence_score * 100} 
                                  className="h-1 my-1"
                                />
                                <div className="text-xs-tight text-gray-500">
                                  Mean: {feature.mean.toFixed(3)} • Std: {feature.std.toFixed(3)} • Stability: {feature.stability_score.toFixed(2)}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Feature Categories */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium flex items-center gap-2">
                            Feature Categories
                            <Tooltip>
                              <TooltipTrigger>
                                <HelpCircle className="h-3 w-3 text-muted-foreground" />
                              </TooltipTrigger>
                              <TooltipContent className="max-w-xs">
                                Audio features grouped by type: spectral (frequency-based), temporal (time-based), and harmonic (pitch-based)
                              </TooltipContent>
                            </Tooltip>
                          </div>
                          <div className="grid grid-cols-2 gap-2">
                            {Object.entries(audioFrequencyAnalysis.feature_categories)
                              .filter(([_, features]) => features.length > 0)
                              .map(([category, features]) => (
                                <div key={category} className="p-2 bg-gray-50 rounded border">
                                  <div className="flex items-center justify-between">
                                    <Badge variant="outline" className="text-xs-tight capitalize">
                                      {category}
                                    </Badge>
                                    <span className="text-xs-tight text-gray-600">{features.length}</span>
                                  </div>
                                  {features.length <= 3 && (
                                    <div className="mt-1 space-y-1">
                                      {features.map((feature, idx) => (
                                        <div key={idx} className="text-xs-tight text-gray-500 truncate">
                                          {feature.replace(/_/g, ' ')}
                                        </div>
                                      ))}
                                    </div>
                                  )}
                                </div>
                              ))}
                          </div>
                        </div>

                        {/* Selected Files Preview */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Selected Files ({is3D ? selectedByAngle.length : selectedPoints2D.length} total)</div>
                          <div className="max-h-24 overflow-y-auto space-y-1">
                            {(is3D ? selectedByAngle : selectedPoints2D).slice(0, 5).map((filename, index) => (
                              <div key={index} className="text-xs-tight font-mono text-blue-700 truncate bg-gray-50 px-2 py-1 rounded border">
                                {filename}
                              </div>
                            ))}
                            {(is3D ? selectedByAngle.length : selectedPoints2D.length) > 5 && (
                              <div className="text-xs-tight text-gray-500 text-center">
                                ... and {(is3D ? selectedByAngle.length : selectedPoints2D.length) - 5} more files
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    ) : analysisType === 'predictions' && batchPrediction ? (
                      <div className="space-y-4">
                        {/* Wav2Vec2 Emotion Prediction Results */}
                        {/* Dominant Emotion */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Dominant Emotion</div>
                          <div className="flex items-center gap-2">
                            <Badge variant="default" className="text-xs-tight capitalize text-white font-normal">
                              {batchPrediction.summary.dominant_emotion}
                            </Badge>
                            <span className="text-xs-tight text-gray-600">
                              {(batchPrediction.summary.dominant_percentage * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>

                        {/* Emotion Distribution */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Emotion Distribution</div>
                          <div className="space-y-1">
                            {Object.entries(batchPrediction.emotion_distribution)
                              .sort(([,a], [,b]) => b - a)
                              .map(([emotion, percentage]) => (
                                <div key={emotion} className="space-y-1">
                                  <div className="flex justify-between text-xs-tight">
                                    <span className="capitalize">{emotion}</span>
                                    <span>{(percentage * 100).toFixed(1)}% ({batchPrediction.emotion_counts[emotion]} files)</span>
                                  </div>
                                  <Progress 
                                    value={percentage * 100} 
                                    className="h-1"
                                  />
                                </div>
                              ))}
                          </div>
                        </div>

                        {/* Individual Predictions */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Individual Predictions ({batchPrediction.individual_predictions.length} total)</div>
                          <div className="max-h-32 overflow-y-auto space-y-1">
                            {batchPrediction.individual_predictions.slice(0, 8).map((pred, index) => (
                              <div key={index} className="text-xs-tight p-2 bg-gray-50 rounded border">
                                <div className="font-mono text-blue-700 truncate">
                                  {pred.filename}
                                </div>
                                <div className="flex items-center gap-2 mt-1">
                                  <Badge variant="outline" className="text-xs-tight capitalize">
                                    {pred.predicted_emotion}
                                  </Badge>
                                  <span className="text-gray-600">
                                    {(pred.confidence * 100).toFixed(1)}%
                                  </span>
                                </div>
                              </div>
                            ))}
                            {batchPrediction.individual_predictions.length > 8 && (
                              <div className="text-xs-tight text-gray-500 text-center pt-1">
                                ... and {batchPrediction.individual_predictions.length - 8} more predictions
                              </div>
                            )}
                          </div>
                        </div>

                        {/* Selected Files */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Selected Files ({is3D ? selectedByAngle.length : selectedPoints2D.length} total)</div>
                          <div className="max-h-24 overflow-y-auto space-y-1">
                            {(is3D ? selectedByAngle : selectedPoints2D).slice(0, 5).map((filename, index) => (
                              <div key={index} className="text-xs-tight font-mono text-blue-700 truncate bg-gray-50 px-2 py-1 rounded border">
                                {filename}
                              </div>
                            ))}
                            {(is3D ? selectedByAngle.length : selectedPoints2D.length) > 5 && (
                              <div className="text-xs-tight text-gray-500 text-center">
                                ... and {(is3D ? selectedByAngle.length : selectedPoints2D.length) - 5} more files
                              </div>
                            )}
                          </div>
                        </div>
                      </div>
                    ) : analysisType === 'common-terms' && whisperAnalysis ? (
                      <div className="space-y-4">
                        {/* Whisper Transcript Analysis */}
                        {/* Summary */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Summary</div>
                          <div className="grid grid-cols-2 gap-2">
                            <div className="text-xs-tight text-gray-500">
                              <span className="text-gray-700 font-medium">Total Words:</span> {whisperAnalysis.summary.total_words}
                            </div>
                            <div className="text-xs-tight text-gray-500">
                              <span className="text-gray-700 font-medium">Unique Words:</span> {whisperAnalysis.summary.unique_words}
                            </div>
                            <div className="text-xs-tight text-gray-500">
                              <span className="text-gray-700 font-medium">Avg/File:</span> {whisperAnalysis.summary.avg_words_per_file.toFixed(1)}
                            </div>
                            <div className="text-xs-tight text-gray-500">
                              <span className="text-gray-700 font-medium">Files:</span> {whisperAnalysis.summary.total_files}
                            </div>
                          </div>
                        </div>

                        {/* Top Common Terms */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Top 5 Common Terms</div>
                          <div className="space-y-2">
                            {whisperAnalysis.common_terms.slice(0, 5).map((term, index) => (
                              <div key={index} className="space-y-1">
                                <div className="flex justify-between text-xs-tight">
                                  <span className="font-mono text-blue-700">"{term.term}"</span>
                                  <span className="text-gray-600">{term.percentage.toFixed(1)}% ({term.count}x)</span>
                                </div>
                                <Progress 
                                  value={term.percentage} 
                                  className="h-1"
                                />
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Individual Transcripts */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Transcripts from Selected Files ({whisperAnalysis.individual_transcripts.length} total)</div>
                          <div className="max-h-48 overflow-y-auto space-y-2">
                            {whisperAnalysis.individual_transcripts.map((transcript, index) => (
                              <div key={index} className="text-xs-tight p-2 bg-gray-50 rounded border">
                                <div className="font-mono text-blue-700 truncate text-xs-tight">
                                  {transcript.filename}
                                </div>
                                <div className="text-gray-600 mt-1 text-xs-tight">
                                  {transcript.word_count} words
                                </div>
                                <div className="text-gray-800 mt-1.5 text-xs-tight leading-relaxed">
                                  "{transcript.transcript}"
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Selected Files Summary */}
                        <div className="space-y-2">
                          <div className="text-sm-tight font-medium">Selection Summary</div>
                          <div className="text-xs-tight text-gray-600 bg-blue-50 p-2 rounded border border-blue-200">
                            {selectedFiles.length} files selected
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="text-xs-tight text-gray-600 text-center">
                        No analysis data available
                      </div>
                    )}
                  </div>
                </TabsContent>
              </Tabs>
            </div>
          )}

        </div>
      </div>
    </div>
    </TooltipProvider>
  );
};
