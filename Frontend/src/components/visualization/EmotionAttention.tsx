import { memo, useRef, useState } from "react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { ChartFrame } from "@/components/charts/ChartFrame";
import { LineChart } from "@/components/charts/LineChart";
import { useAttention } from "@/hooks/useAttention";
import type { EmotionAttentionData, HeadChoice } from "@/lib/attention";
import { audioReference, type AudioSelection } from "@/lib/audioFiles";
import { shade, useChartColors, type ChartColors } from "@/lib/chartColors";
import { momentAttentionNumbers } from "@/lib/chartNumbers";
import { percent } from "@/lib/evaluation";
import { LayerHeadSelect } from "./LayerHeadSelect";

const SIZE = 420;
const LEFT = 50;
const TOP = 10;
const BOTTOM = 42;

const Cells = memo(({ matrix, colors }: { matrix: number[][]; colors: ChartColors }) => {
  const side = SIZE / matrix.length;
  // A few very strong cells would leave the rest pale, so the scale ends at the 99th percentile
  const values = matrix.flat().sort((a, b) => a - b);
  const top = values[Math.floor(values.length * 0.99)] || 1;
  return (
    <>
      {matrix.map((row, r) => row.map((weight, c) => (
        <rect key={`${r}-${c}`} x={LEFT + c * side} y={TOP + r * side} width={side + 0.3} height={side + 0.3} fill={shade(colors, weight / top)} />
      )))}
    </>
  );
});
Cells.displayName = "Cells";

const AttentionMap = ({ data, filename }: { data: EmotionAttentionData; filename: string }) => {
  const colors = useChartColors();
  const svgRef = useRef<SVGSVGElement>(null);
  const [hovered, setHovered] = useState<[number, number] | null>(null);
  const { matrix, times } = data;
  const count = matrix.length;
  const end = times[count];
  const ticks = [0, 0.25, 0.5, 0.75, 1];
  const span = (i: number) => `${times[i].toFixed(2)}–${times[i + 1].toFixed(2)} s`;
  const width = LEFT + SIZE + 14;
  const height = TOP + SIZE + BOTTOM;

  return (
    <ChartFrame title="Which moment looks at which" svgRef={svgRef} filename={filename} data={() => momentAttentionNumbers(data)} help={
      <>
        <p>Both axes are the time in the clip. Pick a moment on the left and read along its row: strongly coloured cells are the moments it looks at.</p>
        <p>A diagonal line means that moments look at themselves and their neighbours. A vertical line means that the whole clip looks at one moment, which then has much influence.</p>
      </>
    }>
      <svg
        ref={svgRef} viewBox={`0 0 ${width} ${height}`} style={{ maxWidth: width }} className="w-full h-auto"
        role="img" aria-label="Attention between the moments of the clip"
        onPointerMove={event => {
          const box = svgRef.current!.getBoundingClientRect();
          const cell = (position: number, start: number) => Math.floor(((position * width) / box.width - start) / (SIZE / count));
          const row = cell(event.clientY - box.top, TOP);
          const column = cell(event.clientX - box.left, LEFT);
          setHovered(row >= 0 && column >= 0 && row < count && column < count ? [row, column] : null);
        }}
        onPointerLeave={() => setHovered(null)}
      >
        <Cells matrix={matrix} colors={colors} />
        {hovered && (
          <rect x={LEFT + (hovered[1] * SIZE) / count} y={TOP + (hovered[0] * SIZE) / count} width={SIZE / count} height={SIZE / count} fill="none" stroke={colors.emphasis} strokeWidth="1.5" />
        )}
        {ticks.map(tick => (
          <g key={tick} fontSize="12" fill={colors.muted}>
            <text x={LEFT + tick * SIZE} y={TOP + SIZE + 16} textAnchor="middle">{(tick * end).toFixed(1)}</text>
            <text x={LEFT - 6} y={TOP + tick * SIZE + 4} textAnchor="end">{(tick * end).toFixed(1)}</text>
          </g>
        ))}
        <text x={LEFT + SIZE / 2} y={height - 8} textAnchor="middle" fontSize="12" fill={colors.ink}>Looks at (s)</text>
        <text x={13} y={TOP + SIZE / 2} textAnchor="middle" fontSize="12" fill={colors.ink} transform={`rotate(-90 13 ${TOP + SIZE / 2})`}>Moment (s)</text>
      </svg>
      <p className="text-xs text-muted-foreground min-h-4">
        {hovered
          ? `${span(hovered[0])} gives ${percent(matrix[hovered[0]][hovered[1]])} of its attention to ${span(hovered[1])}`
          : "Each row adds up to 100%. A stronger colour means more attention."}
      </p>
    </ChartFrame>
  );
};

interface EmotionAttentionProps {
  selectedFile?: AudioSelection;
  model: string;
  dataset?: string;
  head: HeadChoice;
  onHeadChange: (head: HeadChoice) => void;
}

/** Self-attention of an emotion model. */
export const EmotionAttention = ({ selectedFile, model, dataset, head, onHeadChange }: EmotionAttentionProps) => {
  const colors = useChartColors();
  const { data, size, error } = useAttention<EmotionAttentionData>(selectedFile, model, dataset, head);
  const reference = audioReference(selectedFile, dataset);

  const name = `attention_${model}_layer${data?.layer}_head${head.head}`;
  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Attention</CardTitle>
        <p className="text-xs text-muted-foreground">
          To judge a moment of speech, the model looks at the other moments. This shows how one attention head divides its attention.
        </p>
      </CardHeader>
      <CardContent className="space-y-4">
        {size && <LayerHeadSelect {...size} layer={head.layer ?? size.layer} head={head.head}
          onLayerChange={layer => onHeadChange({ ...head, layer })} onHeadChange={next => onHeadChange({ ...head, head: next })} />}
        {!reference && <p className="text-xs text-center text-muted-foreground py-8">Select an audio file to see the model's attention.</p>}
        {error && <p className="text-xs text-destructive">{error}</p>}
        {reference && !data && !error && <p className="text-xs text-center text-muted-foreground py-8">Reading the attention…</p>}
        {data && (
          <>
            {data.analysed_duration < data.total_duration - 0.05 && (
              <p className="text-xs text-muted-foreground">
                Only the first {data.analysed_duration.toFixed(0)} s of {data.total_duration.toFixed(0)} s are analysed.
              </p>
            )}
            <LineChart
              title="Where this head looks, over the whole clip"
              filename={`${name}_received`}
              points={data.received.map((_, i) => `${data.times[i].toFixed(2)} s`)}
              xLabel="Time in the clip" yLabel="Share of the attention" atLeast={0.01}
              format={value => percent(value, 1)}
              help={<p>The higher the line, the more the rest of the clip looks at that moment on average. Peaks are the moments this head finds most useful for the judgement.</p>}
              series={[{ name: "Attention received", color: colors.series[0], values: data.received }]}
            />
            <AttentionMap data={data} filename={name} />
          </>
        )}
      </CardContent>
    </Card>
  );
};
