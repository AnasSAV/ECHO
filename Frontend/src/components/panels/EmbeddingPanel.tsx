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
import { AskButton } from "@/components/assistant/AskButton";
import { HelpTip, HowToRead } from "@/components/common/HelpTip";
import { JobStatus } from "@/components/common/JobStatus";
import { chartAttachment } from "@/lib/assistant";
import { useChartColors } from "@/lib/chartColors";
import { plotNumbers, selectionNumbers, textOf } from "@/lib/chartNumbers";
import { EmbeddingPlot } from "../visualization/EmbeddingPlot";
import { useEmbedding } from "../../contexts/EmbeddingContext";
import { Image, RefreshCw, Eye, Box, Square, BarChart3 } from "lucide-react";
import { getFeatureExplanation } from "@/lib/audioFeatures";
import { isEmotion, isTranscription, modelLabel } from "@/lib/models";
import { rowFilename, type DatasetRow } from "@/lib/datasetRows";
import { datasetLabel, evenSample } from "@/lib/datasets";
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

const METHODS: Record<string, string> = { pca: "PCA", umap: "UMAP", tsne: "t-SNE" };
const HELP = (
  <>
    <p>Each point is a file. The model turns a file into hundreds of numbers; this plot squeezes them into two or three. Points close together sound alike <i>to the model</i>.</p>
    <p>Colour the points by a label: if the colours form groups, the model tells those labels apart. Mixed colours mean that it doesn't. The directions of the axes have no meaning.</p>
    <p>PCA keeps large distances truthful. UMAP and t-SNE show groups more clearly, but the distance between groups and their size mean little.</p>
  </>
);

const NO_FILES: string[] = [];
const NO_ROWS: DatasetRow[] = [];
const NO_PREDICTIONS: Record<string, string> = {};
const NO_ERRORS: Record<string, number> = {};

export const EmbeddingPanel = ({ model = "whisper-base", dataset = "common-voice", rows = NO_ROWS, predictionMap = NO_PREDICTIONS, errors = NO_ERRORS, selectedFile, onFileSelect }: EmbeddingPanelProps) => {
  // A large dataset is only plotted completely on request
  const [completeDataset, setCompleteDataset] = useState<string | null>(null);
  const plottedRows = useMemo(() => completeDataset === dataset ? rows : evenSample(rows), [rows, dataset, completeDataset]);
  const availableFiles = useMemo(() => plottedRows.map(rowFilename), [plottedRows]);
  const chartColors = useChartColors();
  const [reductionMethod, setReductionMethod] = useState("pca");
  const [chosenColor, setChosenColor] = useState<string | null>(null);
  const [isolatedGroup, setIsolatedGroup] = useState<string | null>(null);
  const hasResults = Object.keys(errors).length > 0;
  const colors = useMemo(() => colorOptions(rows, model, hasResults), [rows, model, hasResults]);
  // A column chosen in one dataset may not exist in the next
  const colorId = colors.some(option => option.id === chosenColor) ? chosenColor! : defaultColor(colors);
  const coloring = useMemo(
    () => coloringFor(colors.find(option => option.id === colorId), plottedRows, predictionMap, errors, isTranscription(model), chartColors),
    [colors, colorId, plottedRows, predictionMap, errors, model, chartColors]
  );
  useEffect(() => setIsolatedGroup(null), [colorId, dataset]);
  const [is3D, setIs3D] = useState(false);
  const [selectionMode, setSelectionMode] = useState<'box' | 'lasso'>('box');
  const [chosenAnalysisType, setAnalysisType] = useState<AnalysisType>('audio-features');
  const [selectedByAngle, setSelectedByAngle] = useState<string[]>(NO_FILES);
  const [selectedPoints2D, setSelectedPoints2D] = useState<string[]>(NO_FILES);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analysedFiles, setAnalysedFiles] = useState(0);
  const analysisRequest = useRef<AbortController | null>(null);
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

    const controller = (analysisRequest.current = new AbortController());
    const { signal } = controller;
    setAnalysedFiles(0);
    setIsLoadingAnalysis(true);
    const timeoutId = setTimeout(async () => {
      try {
        const result = await fetchAnalysis(analysisType, selectedFiles, model, dataset, signal, setAnalysedFiles);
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

  const cancelAnalysis = () => {
    analysisRequest.current?.abort();
    setIsLoadingAnalysis(false);
    setAnalysisError(`Cancelled after ${analysedFiles} of ${selectedFiles.length} files. Select the points again to continue; finished files are kept.`);
  };

  const points = embeddingData?.reduced_embeddings;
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
      <div className="h-full bg-card border-r border-gray-200 flex flex-col">
        <div className="panel-header p-3 border-b border-gray-200">
          <h2 className="flex flex-wrap items-center gap-x-3 text-sm font-semibold text-foreground">
            Audio Embeddings
            <HowToRead chart="Audio Embeddings">
              {HELP}
              <p>Draw a box or lasso around points to analyse those files. Double-click to undo a zoom.</p>
            </HowToRead>
            {points && points.length > 0 && !isLoading && (
              <AskButton title="Audio embeddings (the plot)" className="ml-auto" attachment={() => {
                const numbers = plotNumbers(points, coloring);
                return chartAttachment(`Plot of ${datasetLabel(dataset)} by ${modelLabel(model)}${coloring ? `, coloured by ${coloring.label.toLowerCase()}` : ""}`, numbers,
                  `The points are placed with ${METHODS[reductionMethod]} in ${is3D ? 3 : 2} dimensions. ${numbers.about} How to read it: ${textOf(HELP)}`);
              }} />
            )}
          </h2>
        </div>
      
      <div className="flex-1 p-3 bg-panel-background overflow-auto">
        <div className="space-y-3">
          {/* Controls Section */}
          <div className="flex-shrink-0 space-y-2.5">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-1.5">
                {embeddingData && !isLoading && (
                  <Badge variant="outline" className="text-xs bg-primary/10 text-primary border-primary/20">
                    {modelLabel(embeddingData.model)}
                  </Badge>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <Tooltip>
                  <TooltipTrigger asChild>
                    <div>
                      <Select value={reductionMethod} onValueChange={setReductionMethod}>
                        <SelectTrigger className="w-20 h-7 text-xs" aria-label="Way of placing the points">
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
                      aria-label="Compute the embeddings again"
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
            <div className="flex flex-wrap items-center gap-2">
              {/* 3D Toggle */}
              <div className="flex items-center gap-1.5 h-8 px-2 bg-gray-50 rounded-md border border-border">
              <Switch
                id="3d-mode"
                checked={is3D}
                onCheckedChange={setIs3D}
                disabled={isLoading}
              />
              <Label htmlFor="3d-mode" className="text-xs flex items-center gap-1 font-medium cursor-pointer">
                {is3D ? <Box className="h-3 w-3 text-primary" /> : <Square className="h-3 w-3 text-muted-foreground" />}
                <span className={is3D ? "text-primary" : "text-muted-foreground"}>
                {is3D ? '3D' : '2D'}
                </span>
              </Label>
              </div>

              {/* Selection Mode (2D only) */}
              {!is3D && (
              <Select value={selectionMode} onValueChange={(value: 'box' | 'lasso') => setSelectionMode(value)}>
                <SelectTrigger aria-label="Way of selecting points" className="w-20 h-8 text-xs border border-gray-200 rounded-md">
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
              <SelectTrigger aria-label="Analysis of the selection" className="min-w-32 flex-1 h-8 text-xs border border-gray-200 rounded-md">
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
            {plottedRows.length < rows.length && (
              <div className="flex items-center justify-between gap-2 rounded border border-border bg-muted/40 p-2 text-xs">
                {plottedRows.length} of {rows.length.toLocaleString("en")} files, evenly spread
                <Button size="sm" variant="outline" className="h-6" onClick={() => setCompleteDataset(dataset)}>Plot all</Button>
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
            <div className="border border-gray-200 rounded-lg bg-card">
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
                    {analysis && !isLoadingAnalysis && (
                      <AskButton title="Files marked in the plot" attachment={() => {
                        const numbers = selectionNumbers(analysis, selectedFiles.length);
                        return chartAttachment(`${selectedFiles.length} files marked in the plot of ${datasetLabel(dataset)}`, numbers, numbers.about);
                      }} />
                    )}
                  </div>
                </div>
                
                <TabsContent value="analysis" className="mt-0">
                  <div className="p-4 max-h-96 overflow-y-auto">
                    {isLoadingAnalysis ? (
                      <JobStatus
                        key={selectedFiles.join()}
                        label={`Analysing ${analysisType === 'predictions' ? 'predictions' : analysisType === 'common-terms' ? 'transcripts' : 'audio features'}`}
                        done={analysedFiles} total={selectedFiles.length} onCancel={cancelAnalysis}
                      />
                    ) : analysisError ? (
                      <div className="text-xs text-red-600">
                        <div role="alert">{analysisError}</div>
                      </div>
                    ) : analysisType === 'audio-features' && audioFrequencyAnalysis ? (
                      <div className="space-y-4">
                        {/* Summary */}
                        <div className="grid grid-cols-2 gap-4">
                          <div className="space-y-1">
                            <div className="text-xs font-medium">Summary</div>
                            <div className="space-y-1">
                              <div className="text-xs text-gray-500">
                                <span className="text-gray-700 font-medium">Files:</span> {audioFrequencyAnalysis.summary.total_files}
                              </div>
                              <div className="text-xs text-gray-500">
                                <span className="text-gray-700 font-medium">Features:</span> {audioFrequencyAnalysis.summary.total_features_extracted}
                              </div>
                            </div>
                          </div>
                          <div className="space-y-1">
                            <div className="text-xs font-medium">Audio Metrics</div>
                            <div className="space-y-1">
                              <div className="text-xs text-gray-500">
                                <span className="text-gray-700 font-medium">Avg Duration:</span> {audioFrequencyAnalysis.summary.avg_duration.toFixed(1)}s
                              </div>
                              <div className="text-xs text-gray-500">
                                <span className="text-gray-700 font-medium">Avg Tempo:</span> {audioFrequencyAnalysis.summary.avg_tempo.toFixed(0)} BPM
                              </div>
                            </div>
                          </div>
                        </div>

                        {/* Top Features */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium flex items-center gap-2">
                            Top 5 Most Common Features
                            <HelpTip about="this ranking"><p>Features ranked by prevalence and stability across the selected files.</p></HelpTip>
                          </div>
                          <div className="space-y-2">
                            {audioFrequencyAnalysis.most_common_features.slice(0, 5).map((feature, index) => (
                              <div key={index} className="p-2 bg-gray-50 rounded border">
                                <div className="flex justify-between items-start">
                                  <div className="flex items-center gap-2 flex-1">
                                    <span className="font-mono text-blue-700 text-xs font-medium">
                                      {feature.feature.replace(/_/g, ' ').toUpperCase()}
                                    </span>
                                    <HelpTip about={feature.feature.replace(/_/g, ' ')}><p>{getFeatureExplanation(feature.feature)}</p></HelpTip>
                                  </div>
                                  <span className="text-xs text-gray-600">Score: {feature.prevalence_score.toFixed(2)}</span>
                                </div>
                                <Progress 
                                  value={feature.prevalence_score * 100}
                                  aria-label={`Score of ${feature.feature.replace(/_/g, " ")}`}
                                  className="h-1 my-1"
                                />
                                <div className="text-xs text-gray-500">
                                  Mean: {feature.mean.toFixed(3)} • Std: {feature.std.toFixed(3)} • Stability: {feature.stability_score.toFixed(2)}
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Feature Categories */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium flex items-center gap-2">
                            Feature Categories
                            <HelpTip about="the categories"><p>Features grouped by type: spectral (frequencies), temporal (time) and harmonic (pitch).</p></HelpTip>
                          </div>
                          <div className="grid grid-cols-2 gap-2">
                            {Object.entries(audioFrequencyAnalysis.feature_categories)
                              .filter(([_, features]) => features.length > 0)
                              .map(([category, features]) => (
                                <div key={category} className="p-2 bg-gray-50 rounded border">
                                  <div className="flex items-center justify-between">
                                    <Badge variant="outline" className="text-xs capitalize">
                                      {category}
                                    </Badge>
                                    <span className="text-xs text-gray-600">{features.length}</span>
                                  </div>
                                  {features.length <= 3 && (
                                    <div className="mt-1 space-y-1">
                                      {features.map((feature, idx) => (
                                        <div key={idx} className="text-xs text-gray-500 truncate">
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
                          <div className="text-xs font-medium">Selected Files ({is3D ? selectedByAngle.length : selectedPoints2D.length} total)</div>
                          <div className="space-y-1">
                            {(is3D ? selectedByAngle : selectedPoints2D).slice(0, 5).map((filename, index) => (
                              <div key={index} className="text-xs font-mono text-blue-700 truncate bg-gray-50 px-2 py-1 rounded border">
                                {filename}
                              </div>
                            ))}
                            {(is3D ? selectedByAngle.length : selectedPoints2D.length) > 5 && (
                              <div className="text-xs text-gray-500 text-center">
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
                          <div className="text-xs font-medium">Dominant Emotion</div>
                          <div className="flex items-center gap-2">
                            <Badge variant="default" className="text-xs capitalize text-primary-foreground font-normal">
                              {batchPrediction.summary.dominant_emotion}
                            </Badge>
                            <span className="text-xs text-gray-600">
                              {(batchPrediction.summary.dominant_percentage * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>

                        {/* Emotion Distribution */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium">Emotion Distribution</div>
                          <div className="space-y-1">
                            {Object.entries(batchPrediction.emotion_distribution)
                              .sort(([,a], [,b]) => b - a)
                              .map(([emotion, percentage]) => (
                                <div key={emotion} className="space-y-1">
                                  <div className="flex justify-between text-xs">
                                    <span className="capitalize">{emotion}</span>
                                    <span>{(percentage * 100).toFixed(1)}% ({batchPrediction.emotion_counts[emotion]} files)</span>
                                  </div>
                                  <Progress 
                                    value={percentage * 100}
                                    aria-label={emotion}
                                    className="h-1"
                                  />
                                </div>
                              ))}
                          </div>
                        </div>

                        {/* Individual Predictions */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium">Individual Predictions ({batchPrediction.individual_predictions.length} total)</div>
                          <div className="max-h-32 overflow-y-auto space-y-1" tabIndex={0} role="group" aria-label="Files and their results">
                            {batchPrediction.individual_predictions.slice(0, 8).map((pred, index) => (
                              <div key={index} className="text-xs p-2 bg-gray-50 rounded border">
                                <div className="font-mono text-blue-700 truncate">
                                  {pred.filename}
                                </div>
                                <div className="flex items-center gap-2 mt-1">
                                  <Badge variant="outline" className="text-xs capitalize">
                                    {pred.predicted_emotion}
                                  </Badge>
                                  <span className="text-gray-600">
                                    {(pred.confidence * 100).toFixed(1)}%
                                  </span>
                                </div>
                              </div>
                            ))}
                            {batchPrediction.individual_predictions.length > 8 && (
                              <div className="text-xs text-gray-500 text-center pt-1">
                                ... and {batchPrediction.individual_predictions.length - 8} more predictions
                              </div>
                            )}
                          </div>
                        </div>

                        {/* Selected Files */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium">Selected Files ({is3D ? selectedByAngle.length : selectedPoints2D.length} total)</div>
                          <div className="space-y-1">
                            {(is3D ? selectedByAngle : selectedPoints2D).slice(0, 5).map((filename, index) => (
                              <div key={index} className="text-xs font-mono text-blue-700 truncate bg-gray-50 px-2 py-1 rounded border">
                                {filename}
                              </div>
                            ))}
                            {(is3D ? selectedByAngle.length : selectedPoints2D.length) > 5 && (
                              <div className="text-xs text-gray-500 text-center">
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
                          <div className="text-xs font-medium">Summary</div>
                          <div className="grid grid-cols-2 gap-2">
                            <div className="text-xs text-gray-500">
                              <span className="text-gray-700 font-medium">Total Words:</span> {whisperAnalysis.summary.total_words}
                            </div>
                            <div className="text-xs text-gray-500">
                              <span className="text-gray-700 font-medium">Unique Words:</span> {whisperAnalysis.summary.unique_words}
                            </div>
                            <div className="text-xs text-gray-500">
                              <span className="text-gray-700 font-medium">Avg/File:</span> {whisperAnalysis.summary.avg_words_per_file.toFixed(1)}
                            </div>
                            <div className="text-xs text-gray-500">
                              <span className="text-gray-700 font-medium">Files:</span> {whisperAnalysis.summary.total_files}
                            </div>
                          </div>
                        </div>

                        {/* Top Common Terms */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium">Top 5 Common Terms</div>
                          <div className="space-y-2">
                            {whisperAnalysis.common_terms.slice(0, 5).map((term, index) => (
                              <div key={index} className="space-y-1">
                                <div className="flex justify-between text-xs">
                                  <span className="font-mono text-blue-700">"{term.term}"</span>
                                  <span className="text-gray-600">{term.percentage.toFixed(1)}% ({term.count}x)</span>
                                </div>
                                <Progress 
                                  value={term.percentage}
                                  aria-label={term.term}
                                  className="h-1"
                                />
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Individual Transcripts */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium">Transcripts from Selected Files ({whisperAnalysis.individual_transcripts.length} total)</div>
                          <div className="max-h-48 overflow-y-auto space-y-2" tabIndex={0} role="group" aria-label="Results in detail">
                            {whisperAnalysis.individual_transcripts.map((transcript, index) => (
                              <div key={index} className="text-xs p-2 bg-gray-50 rounded border">
                                <div className="font-mono text-blue-700 truncate text-xs">
                                  {transcript.filename}
                                </div>
                                <div className="text-gray-600 mt-1 text-xs">
                                  {transcript.word_count} words
                                </div>
                                <div className="text-gray-800 mt-1.5 text-xs leading-relaxed">
                                  "{transcript.transcript}"
                                </div>
                              </div>
                            ))}
                          </div>
                        </div>

                        {/* Selected Files Summary */}
                        <div className="space-y-2">
                          <div className="text-xs font-medium">Selection Summary</div>
                          <div className="text-xs text-gray-600 bg-blue-50 p-2 rounded border border-blue-200">
                            {selectedFiles.length} files selected
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className="text-xs text-gray-600 text-center">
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
