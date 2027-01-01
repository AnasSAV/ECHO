import { useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { ChartFrame } from "@/components/charts/ChartFrame";
import { useWidth } from "@/hooks/useWidth";
import { loudness, spectrogram, type Spectrogram } from "@/lib/audioSamples";
import { shade, useChartColors, type ChartColors } from "@/lib/chartColors";
import { timelineNumbers } from "@/lib/chartNumbers";
import { percent } from "@/lib/evaluation";
import { usePlaybackPosition } from "@/lib/playback";
import { placeWords, spanAt, timeTicks, type Span, type TimedWord } from "@/lib/timeline";

interface ClipTimelineProps {
  filename: string;
  /** Length of the clip in seconds */
  duration: number;
  samples: Float32Array | null;
  /** Null for models that write no words */
  words: TimedWord[] | null;
  hasWords: boolean;
  wordIndex: number | null;
  onWordChange: (index: number | null) => void;
  saliency: { spans: Span[] | null; note: string; analysed: number };
  attention: { spans: Span[] | null; note: string; analysed: number };
  onPlay: (start: number, end: number) => void;
}

const RIGHT = 10;
const GAP = 10;
const AXIS = 34;

/** The whole drawing of a spectrogram, as an image that is stretched to its place. */
function spectrogramImage({ columns, rows, values }: Spectrogram, colors: ChartColors): string | null {
  const canvas = document.createElement("canvas");
  canvas.width = columns;
  canvas.height = rows;
  const context = canvas.getContext("2d");
  if (!context) return null;
  const ramp = Array.from({ length: 256 }, (_, i) => shade(colors, i / 255).match(/\d+/g)!.map(Number));
  const image = context.createImageData(columns, rows);
  for (let c = 0; c < columns; c++) {
    for (let r = 0; r < rows; r++) {
      const [red, green, blue] = ramp[Math.round(values[c * rows + r] * 255)];
      // Low frequencies at the bottom
      image.data.set([red, green, blue, 255], ((rows - 1 - r) * columns + c) * 4);
    }
  }
  context.putImageData(image, 0, 0);
  return canvas.toDataURL();
}

/** Moves with the player without drawing the rest again. */
const Playhead = ({ x, bottom, color }: { x: (time: number) => number; bottom: number; color: string }) => {
  const position = usePlaybackPosition();
  if (!position) return null;
  return <line data-live x1={x(position)} x2={x(position)} y1={0} y2={bottom} stroke={color} strokeWidth="2" pointerEvents="none" />;
};

const Bars = ({ spans, top, height, x, color, max, faded }: {
  spans: Span[]; top: number; height: number; x: (time: number) => number; color: string; max: number;
  faded?: (span: Span) => boolean;
}) => (
  <>
    {spans.map((span, i) => {
      const barHeight = Math.max(0, (span.value / max) * height);
      const width = Math.max(1, x(span.end) - x(span.start) - (x(span.end) - x(span.start) > 4 ? 1 : 0));
      return <rect key={i} x={x(span.start)} y={top + height - barHeight} width={width} height={barHeight} fill={color} opacity={faded?.(span) ? 0.35 : 1} />;
    })}
  </>
);

/** Everything known about a clip on one time axis: what lines up vertically happens at the same moment. */
export const ClipTimeline = ({
  filename, duration, samples, words, hasWords, wordIndex, onWordChange, saliency, attention, onPlay,
}: ClipTimelineProps) => {
  const colors = useChartColors();
  const svgRef = useRef<SVGSVGElement>(null);
  const [frameRef, width] = useWidth(720);
  // Where the pointer or the arrow keys are
  const [cursor, setCursor] = useState<number | null>(null);
  useEffect(() => setCursor(null), [filename]);

  const left = width < 480 ? 80 : 92;
  const inner = Math.max(80, width - left - RIGHT);
  const x = (time: number) => left + (Math.min(time, duration) / duration) * inner;

  const bars = Math.floor(inner / 3);
  const wave = useMemo(() => (samples ? loudness(samples, bars) : null), [samples, bars]);
  const picture = useMemo(() => (samples ? spectrogramImage(spectrogram(samples), colors) : null), [samples, colors]);
  const placed = useMemo(() => (words ? placeWords(words, duration, inner) : []), [words, duration, inner]);

  const heights = { wave: 48, spectrogram: 92, words: hasWords ? 24 : 0, saliency: 48, attention: 48 };
  const tops = {} as Record<keyof typeof heights, number>;
  let bottom = 4;
  (Object.keys(heights) as (keyof typeof heights)[]).forEach(row => {
    tops[row] = bottom;
    if (heights[row] > 0) bottom += heights[row] + GAP;
  });
  const height = bottom - GAP + 4 + AXIS;
  const plotBottom = height - AXIS;

  const strongest = Math.max(...(attention.spans ?? []).map(span => span.value), 1e-9);
  const word = wordIndex !== null ? words?.[wordIndex] : undefined;

  const timeAt = (clientX: number) => {
    const box = svgRef.current!.getBoundingClientRect();
    const position = ((clientX - box.left) / box.width) * width;
    return position < left - 4 ? null : Math.max(0, Math.min(duration, ((position - left) / inner) * duration));
  };
  const wordAt = (time: number) => {
    const spans = words?.map(({ timestamp: [start, end], text }, index) => ({ start, end, text, index }));
    return spans && spanAt(spans, time);
  };

  const select = (time: number, y?: number) => {
    const spoken = wordAt(time);
    if (spoken && y !== undefined && y >= tops.words && y <= tops.words + heights.words) {
      onWordChange(spoken.index);
      onPlay(spoken.start, spoken.end);
    } else {
      onPlay(time, duration);
    }
  };
  const onClick = (event: PointerEvent<SVGSVGElement> | React.MouseEvent<SVGSVGElement>) => {
    const time = timeAt(event.clientX);
    const box = svgRef.current!.getBoundingClientRect();
    if (time !== null) select(time, ((event.clientY - box.top) / box.height) * height);
  };
  const onKeyDown = (event: KeyboardEvent) => {
    const step = event.shiftKey ? 1 : 0.1;
    const at = cursor ?? 0;
    const next = { ArrowLeft: at - step, ArrowRight: at + step, Home: 0, End: duration }[event.key];
    if (next !== undefined) setCursor(Math.max(0, Math.min(duration, next)));
    else if (event.key === "Enter" || event.key === " ") select(at);
    else return;
    event.preventDefault();
  };

  const describe = (time: number) => {
    const spoken = wordAt(time);
    const important = saliency.spans && spanAt(saliency.spans, time);
    const listened = attention.spans && spanAt(attention.spans, time);
    return [
      `${time.toFixed(2)} s`,
      spoken && `“${spoken.text.trim()}”`,
      important && `saliency ${percent(important.value, 0)}`,
      listened && `attention ${percent(listened.value, 2)}`,
    ].filter(Boolean).join(" · ");
  };

  const label = (row: keyof typeof heights, name: string) => (
    <text x={0} y={tops[row] + heights[row] / 2 + 4} fontSize="12" fill={colors.ink}>{name}</text>
  );
  const missing = (row: keyof typeof heights, text: string) => (
    <text x={left + 6} y={tops[row] + heights[row] / 2 + 4} fontSize="12" fill={colors.muted}>{text}</text>
  );
  const unanalysed = (row: keyof typeof heights, analysed: number) => analysed < duration - 0.05 && (
    <g>
      <rect x={x(analysed)} y={tops[row]} width={x(duration) - x(analysed)} height={heights[row]} fill={colors.grid} opacity="0.5" />
      {x(duration) - x(analysed) > 90 && <text x={x(analysed) + 6} y={tops[row] + heights[row] / 2 + 4} fontSize="12" fill={colors.muted}>not analysed</text>}
    </g>
  );

  return (
    <ChartFrame
      title="The clip on one timeline" svgRef={svgRef} filename={filename}
      data={() => timelineNumbers({ duration, samples, words, hasWords, saliency: saliency.spans, attention: attention.spans })}
      help={
        <>
          <p>All rows share the time axis at the bottom, so whatever is above or below each other happens at the same moment.</p>
          <p><b>Waveform</b>: how loud the clip is. <b>Spectrogram</b>: which pitches are present, low ones at the bottom; {colors.surface === "#ffffff" ? "darker" : "lighter"} is louder.</p>
          {hasWords && <p><b>Words</b>: when the model places each word. Click one to hear it and to explain it.</p>}
          <p><b>Saliency</b>: how much each moment matters for the output; the highest bar is the most important one. <b>Attention</b>: where one attention head looks, as a share of all it looks at.</p>
          <p>High saliency on silence, or attention that never follows the speech, is a reason to distrust a result.</p>
        </>
      }
    >
      <div ref={frameRef}>
        <svg
          ref={svgRef} viewBox={`0 0 ${width} ${height}`} width={width} height={height}
          className="block w-full h-auto cursor-pointer rounded outline-none focus-visible:ring-2 focus-visible:ring-ring touch-pan-y"
          tabIndex={0} role="slider" aria-label="Position in the clip" aria-orientation="horizontal"
          aria-valuemin={0} aria-valuemax={Number(duration.toFixed(2))} aria-valuenow={Number((cursor ?? 0).toFixed(2))} aria-valuetext={describe(cursor ?? 0)}
          onPointerMove={event => setCursor(timeAt(event.clientX))}
          onPointerLeave={() => setCursor(null)}
          onClick={onClick}
          onKeyDown={onKeyDown}
        >
          <rect x={left} y={0} width={inner} height={plotBottom} fill={colors.surface} />
          {word && <rect x={x(word.timestamp[0])} y={0} width={Math.max(2, x(word.timestamp[1]) - x(word.timestamp[0]))} height={plotBottom} fill={colors.series[0]} opacity="0.12" />}

          {label("wave", "Waveform")}
          {wave ? wave.map((value, i) => {
            const barHeight = Math.max(1, value * heights.wave);
            return <rect key={i} x={left + (i * inner) / bars} y={tops.wave + (heights.wave - barHeight) / 2} width={Math.max(1, inner / bars - 1)} height={barHeight} fill={colors.muted} />;
          }) : missing("wave", "Reading the audio…")}

          {label("spectrogram", "Spectrogram")}
          {picture ? <image href={picture} x={left} y={tops.spectrogram} width={inner} height={heights.spectrogram} preserveAspectRatio="none" /> : missing("spectrogram", "Reading the audio…")}
          <text x={left - 5} y={tops.spectrogram + 10} textAnchor="end" fontSize="11" fill={colors.muted}>8 kHz</text>
          <text x={left - 5} y={tops.spectrogram + heights.spectrogram} textAnchor="end" fontSize="11" fill={colors.muted}>0</text>

          {hasWords && label("words", "Words")}
          {hasWords && !words && missing("words", "Listening for words…")}
          {hasWords && words?.length === 0 && missing("words", "No words")}
          {placed.map(({ index, text, x: at, width: boxWidth }) => (
            <g key={index}>
              <title>{words![index].text}</title>
              <rect x={left + at + 0.5} y={tops.words + 0.5} width={Math.max(1, boxWidth - 1)} height={heights.words - 1} rx="3"
                fill={index === wordIndex ? colors.series[0] : colors.grid} stroke={colors.surface} />
              <text x={left + at + boxWidth / 2} y={tops.words + 16} textAnchor="middle" fontSize="12" fill={index === wordIndex ? (colors.surface === "#ffffff" ? "#ffffff" : "#000000") : colors.ink}>{text}</text>
            </g>
          ))}

          {label("saliency", "Saliency")}
          {saliency.spans
            ? <Bars spans={saliency.spans} top={tops.saliency} height={heights.saliency} x={x} color={colors.series[1]} max={1} />
            : missing("saliency", saliency.note)}
          {saliency.spans && unanalysed("saliency", saliency.analysed)}

          {label("attention", "Attention")}
          {attention.spans
            ? <Bars spans={attention.spans} top={tops.attention} height={heights.attention} x={x} color={colors.series[0]} max={strongest} />
            : missing("attention", attention.note)}
          {attention.spans && unanalysed("attention", attention.analysed)}
          {(["saliency", "attention"] as const).map(row => (
            <line key={row} x1={left} x2={left + inner} y1={tops[row] + heights[row]} y2={tops[row] + heights[row]} stroke={colors.grid} />
          ))}

          <line x1={left} x2={left + inner} y1={plotBottom} y2={plotBottom} stroke={colors.axis} />
          {timeTicks(duration, inner).map(tick => (
            <g key={tick}>
              <line x1={x(tick)} x2={x(tick)} y1={plotBottom} y2={plotBottom + 4} stroke={colors.axis} />
              <text x={x(tick)} y={plotBottom + 17} textAnchor={x(tick) > left + inner - 14 ? "end" : "middle"} fontSize="12" fill={colors.muted}>{tick}</text>
            </g>
          ))}
          <text x={0} y={plotBottom + 17} fontSize="12" fill={colors.ink}>Time (s)</text>

          <Playhead x={x} bottom={plotBottom} color={colors.series[7]} />
          {cursor !== null && <line data-live x1={x(cursor)} x2={x(cursor)} y1={0} y2={plotBottom} stroke={colors.emphasis} strokeDasharray="3 3" pointerEvents="none" />}
        </svg>
      </div>
      <p className="min-h-[1.25rem] text-xs text-muted-foreground tabular-nums">
        {cursor !== null ? describe(cursor) : "Point at a moment to read its values; click to play from there. With the keyboard: arrow keys to move, Enter to play."}
      </p>
    </ChartFrame>
  );
};
