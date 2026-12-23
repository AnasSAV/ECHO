import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Fragment, useState, useEffect } from "react";
import { postJson } from "@/lib/api";
import { audioReference, type AudioSelection } from "@/lib/audioFiles";

interface AttentionPair {
  from_word: string;
  to_word: string;
  from_time: [number, number];
  to_time: [number, number];
  attention_weight: number;
  from_index: number;
  to_index: number;
}

interface TimestampAttention {
  time: number;
  attention: number;
}

/** POST /inferences/attention-pairs */
interface AttentionData {
  attention_pairs: AttentionPair[];
  timestamp_attention: TimestampAttention[];
  /** Per word, the share of its attention on the decoder's start tokens */
  start_token_attention: number[];
  /** Share of the head's listening that falls inside the clip rather than on the padding after it */
  attention_in_clip: number;
  total_duration: number;
  /** Less than total_duration when the clip is longer than Whisper's 30 s window */
  analysed_duration: number;
  model?: string;
  word_chunks: { text: string; timestamp: [number, number] }[];
  sequence_length?: number;
}

interface AttentionVisualizationProps {
  selectedFile?: AudioSelection;
  model?: string;
  dataset?: string;
}

// Decoder size of each model (whisper-large is large-v3)
const DECODER_SIZE: Record<string, { layers: number; heads: number }> = {
  "whisper-base": { layers: 6, heads: 8 },
  "whisper-large": { layers: 32, heads: 20 },
};

export const AttentionVisualization = ({ selectedFile, model, dataset }: AttentionVisualizationProps) => {
  const { layers, heads } = DECODER_SIZE[model ?? ""] ?? DECODER_SIZE["whisper-base"];
  const [chosenLayer, setSelectedLayer] = useState<number | null>(null);
  const [chosenHead, setSelectedHead] = useState(0);
  // The middle layer usually shows the clearest word-to-word patterns
  const selectedLayer = chosenLayer !== null && chosenLayer < layers ? chosenLayer : Math.floor(layers / 2);
  const selectedHead = chosenHead < heads ? chosenHead : 0;
  const [attentionData, setAttentionData] = useState<AttentionData | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setAttentionData(null);
    setError(null);
    const reference = audioReference(selectedFile, dataset);
    if (!reference || !model?.includes('whisper')) {
      setIsLoading(false);
      return;
    }

    const controller = new AbortController();
    const { signal } = controller;
    setIsLoading(true);
    postJson<AttentionData>("/inferences/attention-pairs", { model, layer: selectedLayer, head: selectedHead, ...reference }, signal)
      .then(data => {
        if (!signal.aborted) setAttentionData(data);
      })
      .catch(err => {
        if (signal.aborted) return;
        console.error("Failed to load attention:", err);
        setError(err instanceof Error ? err.message : "Unknown error");
      })
      .finally(() => {
        if (!signal.aborted) setIsLoading(false);
      });

    return () => controller.abort();
  }, [selectedFile, model, dataset, selectedLayer, selectedHead]);

  const renderWordPairsMatrix = () => {
    if (!attentionData?.attention_pairs) return null;

    const pairs = attentionData.attention_pairs;
    // Rows and columns are word positions: the same word can occur more than once
    const words = attentionData.word_chunks.map(chunk => chunk.text);
    const matrix: (number | undefined)[][] = words.map(() => []);
    pairs.forEach(pair => {
      matrix[pair.from_index][pair.to_index] = pair.attention_weight;
    });
    // Colours are relative to the strongest link between two different words
    const strongest = Math.max(
      ...pairs.filter(p => p.from_index !== p.to_index).map(p => p.attention_weight),
      1e-9
    );

    // Get top pairs for display (exclude self-attention pairs)
    const topPairs = pairs
      .filter(pair => pair.from_index !== pair.to_index) // Exclude self-attention
      .sort((a, b) => b.attention_weight - a.attention_weight)
      .slice(0, 10);

    return (
      <div className="space-y-4">
        {/* Attention Matrix */}
        <Card>
          <CardHeader>
            <CardTitle className="text-xs">Word-to-Word Attention Matrix</CardTitle>
            <p className="text-xs text-muted-foreground">
              Each row shows where a word's attention goes, in percent. Whisper writes from left to right,
              so a word only attends to itself, earlier words, and the start of the transcript.
            </p>
          </CardHeader>
          <CardContent>
            {/* Limit matrix display size for performance and readability */}
            {words.length > 50 ? (
              <div className="text-xs text-muted-foreground p-4">
                Attention matrix too large to display ({words.length}x{words.length}). 
                Showing top attention pairs below instead.
              </div>
            ) : (
              <div className="grid gap-1" style={{ gridTemplateColumns: `repeat(${words.length + 2}, minmax(0, 1fr))` }}>
                <div></div>
                <div className="text-[9px] p-1 text-center font-medium truncate" title="The decoder's start tokens">
                  (start)
                </div>
                {words.map((word, i) => (
                  <div key={i} className="text-[9px] p-1 text-center font-medium truncate" title={word}>
                    {word.length > 6 ? word.substring(0, 6) + '...' : word}
                  </div>
                ))}
                
                {words.map((fromWord, i) => (
                <Fragment key={`row-${i}`}>
                  <div className="text-[9px] p-1 font-medium truncate" title={fromWord}>
                    {fromWord.length > 8 ? fromWord.substring(0, 8) + '...' : fromWord}
                  </div>
                  <div
                    className="aspect-square border border-gray-200 text-[9px] flex items-center justify-center text-muted-foreground"
                    title={`${fromWord} → start of the transcript: ${(attentionData.start_token_attention[i] * 100).toFixed(2)}%`}
                  >
                    {(attentionData.start_token_attention[i] * 100).toFixed(0)}
                  </div>
                  {words.map((toWord, j) => {
                    const weight = matrix[i][j];
                    if (weight === undefined) {
                      return <div key={`cell-${i}-${j}`} className="aspect-square" title={`${toWord} comes after ${fromWord}`} />;
                    }
                    // Attention to itself is usually the largest value; grey keeps it from hiding the rest
                    const intensity = i === j ? 0 : weight / strongest;
                    return (
                      <div
                        key={`cell-${i}-${j}`}
                        className="aspect-square border border-gray-200 text-[9px] flex items-center justify-center cursor-pointer hover:border-gray-400 transition-all"
                        style={{
                          backgroundColor: i === j ? 'rgba(0, 0, 0, 0.1)' : `rgba(59, 130, 246, ${intensity})`,
                          color: intensity > 0.6 ? 'white' : 'black',
                          minWidth: '20px',
                          minHeight: '20px'
                        }}
                        title={`${fromWord} → ${toWord}: ${(weight * 100).toFixed(2)}%`}
                      >
                        {(weight * 100).toFixed(0)}
                      </div>
                    );
                  })}
                </Fragment>
              ))}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Top Attention Pairs */}
        <Card>
          <CardHeader>
            <CardTitle className="text-xs">Strongest Attention Relationships</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="space-y-2">
              {topPairs.map((pair, i) => (
                <div key={i} className="flex items-center justify-between p-2 bg-gray-50 rounded">
                  <div className="flex items-center space-x-2">
                    <Badge variant="outline">{pair.from_word}</Badge>
                    <span className="text-muted-foreground">→</span>
                    <Badge variant="outline">{pair.to_word}</Badge>
                  </div>
                  <div className="text-xs font-medium">
                    {(pair.attention_weight * 100).toFixed(1)}%
                  </div>
                </div>
              ))}
            </div>
          </CardContent>
        </Card>
      </div>
    );
  };

  const renderTimelineView = () => {
    if (!attentionData?.timestamp_attention) return null;

    const timestamps = attentionData.timestamp_attention;
    if (timestamps.length === 0) return null;

    try {
      const attentionValues = timestamps.map(t => t.attention || 0);
      
      // Check for valid data
      if (attentionValues.length === 0 || attentionValues.some(val => isNaN(val))) {
        return <div className="text-red-500 p-4">Invalid attention data</div>;
      }
      
      const minVal = Math.min(...attentionValues);
      const maxVal = Math.max(...attentionValues);
      const range = maxVal - minVal;
      
      // Always use full 0-1 scale for maximum visual clarity
      const normalizedValues = attentionValues.map(val => (val - minVal) / (range || 1));
    
    // Responsive width based on audio duration and number of points
    const duration = attentionData.analysed_duration;
    const minWidth = 800;
    const maxWidth = 1200;
    const width = Math.min(maxWidth, Math.max(minWidth, duration * 60)); // 60px per second, with limits
    const height = 250;
    const padding = 80; // Increased padding for better label spacing

    return (
      <Card>
        <CardHeader>
          <CardTitle className="text-xs">Attention Timeline</CardTitle>
          <p className="text-xs text-muted-foreground">
            Where in the audio this head listens while Whisper writes the transcript.{" "}
            {(attentionData.attention_in_clip * 100).toFixed(0)}% of its attention falls inside the clip; the rest goes to
            the silence Whisper adds to fill 30 seconds.
          </p>
        </CardHeader>
        <CardContent>
          <div className="flex justify-center overflow-x-auto">
            <svg width={width} height={height} className="border rounded bg-white" style={{minWidth: `${width}px`}}>
              {/* Grid lines for reference */}
              {[0, 0.2, 0.4, 0.6, 0.8, 1].map(ratio => {
                const y = padding + (1 - ratio) * (height - 2 * padding);
                const actualValue = minVal + ratio * range;
                return (
                  <g key={`grid-${ratio}`}>
                    <line
                      x1={padding}
                      y1={y}
                      x2={width - padding}
                      y2={y}
                      stroke={ratio === 0 || ratio === 1 ? "#666" : "#e5e5e5"}
                      strokeWidth={ratio === 0 || ratio === 1 ? "2" : "1"}
                      strokeDasharray={ratio === 0 || ratio === 1 ? "none" : "2,2"}
                    />
                    <text x={padding - 15} y={y + 4} textAnchor="end" className="text-xs fill-gray-600">
                      {(actualValue * 100).toFixed(2)}%
                    </text>
                  </g>
                );
              })}
              
              {/* Smooth attention curve */}
              <polyline
                points={normalizedValues.map((val, i) => {
                  const x = padding + (i / (normalizedValues.length - 1)) * (width - 2 * padding);
                  const y = padding + (1 - val) * (height - 2 * padding);
                  return `${x},${y}`;
                }).join(' ')}
                fill="none"
                stroke="#2563eb"
                strokeWidth="2"
              />
              
              {/* Data points */}
              {normalizedValues.map((val, i) => {
                const x = padding + (i / (normalizedValues.length - 1)) * (width - 2 * padding);
                const y = padding + (1 - val) * (height - 2 * padding);
                const originalVal = attentionValues[i];
                
                return (
                  <circle
                    key={`point-${i}`}
                    cx={x}
                    cy={y}
                    r="3"
                    fill="#2563eb"
                    stroke="white"
                    strokeWidth="1"
                    className="hover:r-4 transition-all"
                  >
                    <title>
                      Time: {timestamps[i].time.toFixed(2)}s
                      Attention: {(originalVal * 100).toFixed(4)}%
                    </title>
                  </circle>
                );
              })}
              
              {/* Time axis - adaptive markers based on duration */}
              {(() => {
                const numMarkers = duration > 10 ? 6 : 5;
                const markers = Array.from({ length: numMarkers }, (_, i) => i / (numMarkers - 1));
                
                return markers.map(ratio => {
                  const x = padding + ratio * (width - 2 * padding);
                  const timeIndex = Math.floor(ratio * (timestamps.length - 1));
                  const time = timestamps[timeIndex]?.time || 0;
                  return (
                    <g key={`time-${ratio}`}>
                      <line x1={x} y1={height - padding} x2={x} y2={height - padding + 5} stroke="#666" />
                      <text x={x} y={height - padding + 18} textAnchor="middle" className="text-xs fill-gray-600">
                        {time.toFixed(1)}s
                      </text>
                    </g>
                  );
                });
              })()}
              
              {/* Axis labels */}
              <text x={width / 2} y={height - 15} textAnchor="middle" className="text-sm font-medium fill-gray-700">
                Time (seconds)
              </text>
              <text x={20} y={height / 2} textAnchor="middle" className="text-sm font-medium fill-gray-700" transform={`rotate(-90, 20, ${height / 2})`}>
                Attention Values
              </text>
            </svg>
          </div>
          
          {/* Simple stats */}
          <div className="mt-4 flex justify-center gap-6 text-xs flex-wrap">
            <div><span className="font-medium">Duration:</span> {duration.toFixed(1)}s</div>
            <div><span className="font-medium">Min:</span> {(minVal * 100).toFixed(4)}%</div>
            <div><span className="font-medium">Max:</span> {(maxVal * 100).toFixed(4)}%</div>
            <div><span className="font-medium">Range:</span> {(range * 100).toFixed(4)}%</div>
            <div><span className="font-medium">Points:</span> {attentionValues.length}</div>
            <div><span className="font-medium">Resolution:</span> {(duration / attentionValues.length * 1000).toFixed(0)}ms</div>
          </div>
          
          <div className="mt-2 text-xs text-center text-gray-500">
            Hover over points for exact values • Scale adjusted to show all differences
          </div>
        </CardContent>
      </Card>
    );
    } catch (error) {
      console.error('Error rendering timeline:', error);
      return (
        <Card>
          <CardHeader>
            <CardTitle>Attention Timeline</CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-red-500 p-4">
              Error displaying attention timeline. Please try again.
            </div>
          </CardContent>
        </Card>
      );
    }
  };

  if (isLoading) {
    return (
      <Card>
        <CardHeader>
          <CardTitle className="text-xs">Attention Analysis</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="flex items-center justify-center py-8">
            <div className="flex items-center space-x-2">
              <div className="animate-spin rounded-full h-4 w-4 border-b-2 border-primary"></div>
              <span className="text-xs text-muted-foreground">Extracting attention patterns...</span>
            </div>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (error) {
    return (
      <Card>
        <CardHeader>
          <CardTitle className="text-xs">Attention Analysis</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center py-8">
            <div className="text-red-500 text-xs">{error}</div>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (!selectedFile || !model?.includes('whisper')) {
    return (
      <Card>
        <CardHeader>
          <CardTitle className="text-xs">Attention Analysis</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center text-xs text-muted-foreground py-8">
            Select a Whisper model and audio file to analyze attention patterns
          </div>
        </CardContent>
      </Card>
    );
  }

  return (
    <div className="space-y-4">
      {/* Controls */}
      <Card>
        <CardHeader>
          <CardTitle className="text-xs">Attention Configuration</CardTitle>
        </CardHeader>
        <CardContent className="space-y-4">
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="text-xs font-medium">Layer</label>
              <Select value={selectedLayer.toString()} onValueChange={(v) => setSelectedLayer(parseInt(v))}>
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {Array.from({ length: layers }, (_, i) => (
                <SelectItem key={i} value={i.toString()}>Layer {i}</SelectItem>
                ))}
              </SelectContent>
              </Select>
            </div>
            
            <div>
              <label className="text-xs font-medium">Head</label>
              <Select value={selectedHead.toString()} onValueChange={(v) => setSelectedHead(parseInt(v))}>
                <SelectTrigger className="h-8 text-xs">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {Array.from({ length: heads }, (_, i) => (
                    <SelectItem key={i} value={i.toString()}>Head {i}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
            </div>
          </div>

          {attentionData && (
            <div className="text-xs text-muted-foreground">
              Model: {attentionData.model} | Words: {attentionData.word_chunks?.length || 0} | 
              Sequence Length: {attentionData.sequence_length}
              {attentionData.analysed_duration < attentionData.total_duration - 0.05 && (
                <span> | Only the first {attentionData.analysed_duration.toFixed(0)} s of {attentionData.total_duration.toFixed(0)} s are analysed</span>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Attention Views */}
      <Tabs defaultValue="pairs" className="w-full">
        <TabsList className="grid w-full grid-cols-2">
          <TabsTrigger value="pairs" className="text-xs">Word Pairs</TabsTrigger>
          <TabsTrigger value="timeline" className="text-xs">Timeline</TabsTrigger>
        </TabsList>
        
        <TabsContent value="pairs" className="mt-4">
          {renderWordPairsMatrix()}
        </TabsContent>
        
        <TabsContent value="timeline" className="mt-4">
          {renderTimelineView()}
        </TabsContent>
      </Tabs>
    </div>
  );
};