import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Fragment } from "react";
import { AskButton } from "@/components/assistant/AskButton";
import { LineChart } from "@/components/charts/LineChart";
import { HowToRead } from "@/components/common/HelpTip";
import { useAttention } from "@/hooks/useAttention";
import { DEFAULT_HEAD, type AttentionData, type HeadChoice } from "@/lib/attention";
import { chartAttachment } from "@/lib/assistant";
import type { AudioSelection } from "@/lib/audioFiles";
import { inkOnShade, shade, useChartColors } from "@/lib/chartColors";
import { textOf, wordAttentionNumbers } from "@/lib/chartNumbers";
import { percent } from "@/lib/evaluation";
import { isTranscription, modelLabel } from "@/lib/models";
import { LayerHeadSelect } from "./LayerHeadSelect";

interface AttentionVisualizationProps {
  selectedFile?: AudioSelection;
  model?: string;
  dataset?: string;
  /** The word being looked at elsewhere; its row is marked */
  wordIndex?: number | null;
  onWordChange?: (index: number) => void;
  head?: HeadChoice;
  onHeadChange?: (head: HeadChoice) => void;
}

const MATRIX_HELP = (
  <>
    <p>Pick a word on the left and read along its row: the numbers say how much of its attention goes to each earlier word, in percent.</p>
    <p>A stronger colour means more attention, compared with the strongest link between two different words. The grey diagonal is a word looking at itself.</p>
    <p>Many heads look mostly at the start of the transcript; that is normal and says little. Try other layers and heads to find one that links words.</p>
  </>
);

/** Attention of a transcription model. */
export const AttentionVisualization = ({ selectedFile, model, dataset, wordIndex = null, onWordChange, head = DEFAULT_HEAD, onHeadChange }: AttentionVisualizationProps) => {
  const colors = useChartColors();
  const { data: attentionData, size, isLoading, error } = useAttention<AttentionData>(
    selectedFile, isTranscription(model) ? model : undefined, dataset, head);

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
            <div className="flex flex-wrap items-center gap-3">
              <CardTitle className="text-xs">Word-to-Word Attention Matrix</CardTitle>
              <HowToRead chart="Word-to-Word Attention Matrix">{MATRIX_HELP}</HowToRead>
              <AskButton title="Word-to-word attention" className="ml-auto" attachment={() => {
                const numbers = wordAttentionNumbers(attentionData);
                return chartAttachment(`Attention between words, layer ${attentionData.layer}, head ${head.head}`, numbers, `${numbers.about} How to read it: ${textOf(MATRIX_HELP)}`);
              }} />
            </div>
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
              // Cells keep a readable size; a long transcript scrolls sideways
              <div className="overflow-x-auto pb-1" tabIndex={0} role="group" aria-label="Attention between words, scrolls sideways">
              <div className="grid gap-1 w-max min-w-full" style={{ gridTemplateColumns: `6rem repeat(${words.length + 1}, minmax(2.75rem, 4.5rem))` }}>
                <div></div>
                <div className="text-xs p-1 text-center font-medium truncate" title="The decoder's start tokens">
                  (start)
                </div>
                {words.map((word, i) => (
                  <div key={i} className="text-xs p-1 text-center font-medium truncate" title={word}>
                    {word}
                  </div>
                ))}
                
                {words.map((fromWord, i) => (
                <Fragment key={`row-${i}`}>
                  <button
                    type="button"
                    aria-pressed={wordIndex === i}
                    className={`sticky left-0 z-10 text-xs p-1 font-medium truncate text-left rounded ${wordIndex === i ? "bg-primary text-primary-foreground" : "bg-card hover:bg-muted"}`}
                    title={`${fromWord}: look at this word`}
                    onClick={() => onWordChange?.(i)}
                  >
                    {fromWord}
                  </button>
                  <div
                    className="h-8 border border-border text-xs flex items-center justify-center text-muted-foreground"
                    title={`${fromWord} → start of the transcript: ${(attentionData.start_token_attention[i] * 100).toFixed(2)}%`}
                  >
                    {(attentionData.start_token_attention[i] * 100).toFixed(0)}
                  </div>
                  {words.map((toWord, j) => {
                    const weight = matrix[i][j];
                    if (weight === undefined) {
                      return <div key={`cell-${i}-${j}`} className="h-8" title={`${toWord} comes after ${fromWord}`} />;
                    }
                    // Attention to itself is usually the largest value; grey keeps it from hiding the rest
                    const intensity = i === j ? 0 : weight / strongest;
                    return (
                      <div
                        key={`cell-${i}-${j}`}
                        className="h-8 border border-border text-xs flex items-center justify-center"
                        style={{
                          backgroundColor: i === j ? colors.grid : shade(colors, intensity),
                          color: i === j ? colors.ink : inkOnShade(colors, intensity),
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
    if (!attentionData?.timestamp_attention?.length) return null;
    const timestamps = attentionData.timestamp_attention;
    return (
      <Card>
        <CardHeader>
          <CardTitle className="text-xs">Attention Timeline</CardTitle>
          <p className="text-xs text-muted-foreground">
            Where in the audio this head listens while Whisper writes the transcript.{" "}
            {percent(attentionData.attention_in_clip, 0)} of its attention falls inside the clip; the rest goes to
            the silence Whisper adds to fill 30 seconds.
          </p>
        </CardHeader>
        <CardContent>
          <LineChart
            title="Where this head listens"
            filename={`attention_over_time_${model}_layer${attentionData.layer}_head${head.head}`}
            points={timestamps.map(({ time }) => `${time.toFixed(1)} s`)}
            xLabel="Time in the clip" yLabel="Share of the attention" atLeast={0.001}
            format={value => percent(value, 2)}
            series={[{ name: "Attention", color: colors.series[0], values: timestamps.map(({ attention }) => attention) }]}
            help={
              <>
                <p>The higher the line, the more this head listens to that moment while the transcript is written.</p>
                <p>Peaks on speech and valleys in pauses are what to hope for. A flat line, or a peak on silence, means this head does something else.</p>
                <p>The Timeline tab shows the same line under the waveform and the words.</p>
              </>
            }
          />
        </CardContent>
      </Card>
    );
  };

  if (isLoading && !size) {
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

  if (error && !size) {
    return (
      <Card>
        <CardHeader>
          <CardTitle className="text-xs">Attention Analysis</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="text-center py-8">
            <div className="text-red-600 text-xs">{error}</div>
          </div>
        </CardContent>
      </Card>
    );
  }

  if (!selectedFile || !isTranscription(model)) {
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
          {size && (
            <LayerHeadSelect {...size} layer={head.layer ?? size.layer} head={head.head}
              onLayerChange={layer => onHeadChange?.({ ...head, layer })} onHeadChange={next => onHeadChange?.({ ...head, head: next })} />
          )}
          {isLoading && <div className="text-xs text-muted-foreground">Extracting attention patterns...</div>}
          {error && <div className="text-xs text-red-600">{error}</div>}

          {attentionData && (
            <div className="text-xs text-muted-foreground">
              Model: {modelLabel(attentionData.model)} | Words: {attentionData.word_chunks?.length || 0} | 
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