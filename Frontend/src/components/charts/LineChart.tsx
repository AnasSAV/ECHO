import { useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { useWidth } from "@/hooks/useWidth";
import { useChartColors } from "@/lib/chartColors";
import { ChartFrame } from "./ChartFrame";

export interface Series {
  name: string;
  color: string;
  values: (number | null)[];
  /** Lowest and highest value at each point, drawn as a band */
  range?: [number[], number[]];
  dashed?: boolean;
  /** A level to compare with, without a dot at every point */
  unmarked?: boolean;
}

interface LineChartProps {
  title: string;
  /** One label per point, evenly spaced */
  points: string[];
  xLabel: string;
  yLabel: string;
  series: Series[];
  yMax?: number;
  /** The axis goes up to this even if every value is smaller, so tiny differences look tiny */
  atLeast?: number;
  format: (value: number) => string;
  /** Point drawn as the starting situation, e.g. the unchanged clip */
  reference?: { index: number; label: string };
  filename: string;
  /** How to read the chart, in a few plain sentences */
  help?: ReactNode;
  /** What the chart comes to, if that can be said in a sentence. For questions about it */
  about?: string;
}

const MAX_WIDTH = 740;
const HEIGHT = 260;
const LEFT = 64;
const RIGHT = 16;
const TOP = 14;
const BOTTOM = 46;

/** A round step that gives four or five gridlines. */
function niceStep(max: number): number {
  const raw = max / 4;
  const power = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 2.5, 5, 10].map(m => m * power).find(step => step >= raw - 1e-12)!;
}

export const LineChart = ({ title, points, xLabel, yLabel, series, yMax, atLeast = 0.19, format, reference, filename, help, about }: LineChartProps) => {
  const { ink: INK, muted: MUTED, grid: GRID, axis, surface } = useChartColors();
  // Drawn at its real width, so the text has the same size on every screen
  const [frameRef, frameWidth] = useWidth(640);
  const WIDTH = Math.max(260, Math.min(MAX_WIDTH, frameWidth));
  const svgRef = useRef<SVGSVGElement>(null);
  const [hovered, setHovered] = useState<number | null>(null);

  const all = series.flatMap(s => [...s.values, ...(s.range?.[1] ?? [])]).filter((v): v is number => v !== null);
  const top = yMax ?? Math.max(...all, atLeast) * 1.05;
  const step = niceStep(top);
  const max = yMax ?? Math.ceil(top / step) * step;
  const ticks = Array.from({ length: Math.floor(max / step + 1e-9) + 1 }, (_, i) => i * step);

  const x = (i: number) => LEFT + (points.length > 1 ? i / (points.length - 1) : 0.5) * (WIDTH - LEFT - RIGHT);
  const y = (value: number) => TOP + (1 - Math.min(value, max) / max) * (HEIGHT - TOP - BOTTOM);
  const path = (values: (number | null)[]) => values
    .map((v, i) => (v === null ? "" : `${i === 0 || values[i - 1] === null ? "M" : "L"}${x(i)},${y(v)}`)).join("");

  // With many points, only some are labelled and none are marked
  const labelEvery = Math.ceil((points.length * Math.max(48, ...points.map(p => p.length * 7 + 12))) / (WIDTH - LEFT - RIGHT));

  const pointAt = (clientX: number) => {
    const box = svgRef.current!.getBoundingClientRect();
    const position = ((clientX - box.left) / box.width) * WIDTH;
    const ratio = (position - LEFT) / (WIDTH - LEFT - RIGHT);
    return Math.max(0, Math.min(points.length - 1, Math.round(ratio * (points.length - 1))));
  };

  // The arrow keys show the values that the pointer shows
  const onKeyDown = (event: KeyboardEvent) => {
    const step = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
    if (!step) return;
    event.preventDefault();
    setHovered(before => Math.max(0, Math.min(points.length - 1, before === null ? 0 : before + step)));
  };

  // Shares as percentages, the way they are shown
  const isPercent = format(1).endsWith("%");
  const exact = (value: number | null) => (value === null ? null : Number((isPercent ? value * 100 : value).toFixed(2)));
  const data = () => ({
    about,
    columns: [xLabel, ...series.flatMap(s => [s.name, ...(s.range ? [`${s.name}, lowest`, `${s.name}, highest`] : [])]).map(name => (isPercent ? `${name} (%)` : name))],
    rows: points.map((point, i) => [point, ...series.flatMap(s => [s.values[i], ...(s.range ? [s.range[0][i], s.range[1][i]] : [])].map(exact))]),
  });

  return (
    <ChartFrame title={title} svgRef={svgRef} filename={filename} help={help} data={data}>
      {series.length > 1 && (
        <div className="flex flex-wrap gap-4 text-xs mb-1">
          {series.map(s => (
            <span key={s.name} className="flex items-center gap-1.5">
              <svg width="18" height="8" aria-hidden><line x1="0" y1="4" x2="18" y2="4" stroke={s.color} strokeWidth="2" strokeDasharray={s.dashed ? "4 3" : undefined} /></svg>
              {s.name}
            </span>
          ))}
        </div>
      )}
      <div className="relative" ref={frameRef} style={{ maxWidth: MAX_WIDTH }}>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
          className="w-full h-auto rounded outline-none focus-visible:ring-2 focus-visible:ring-ring"
          role="img"
          aria-label={`${title}: ${series.map(s => `${s.name} ${s.values.map((v, i) => (v === null ? "" : `${points[i]} ${format(v)}`)).join(", ")}`).join("; ")}`}
          onPointerMove={event => setHovered(pointAt(event.clientX))}
          onPointerLeave={() => setHovered(null)}
          tabIndex={0}
          onKeyDown={onKeyDown}
          onBlur={() => setHovered(null)}
        >
          {ticks.map(tick => (
            <g key={tick}>
              <line x1={LEFT} x2={WIDTH - RIGHT} y1={y(tick)} y2={y(tick)} stroke={tick === 0 ? axis : GRID} />
              <text x={LEFT - 8} y={y(tick) + 4} textAnchor="end" fontSize="12" fill={MUTED}>{format(tick)}</text>
            </g>
          ))}
          {reference && (
            <line x1={x(reference.index)} x2={x(reference.index)} y1={TOP} y2={HEIGHT - BOTTOM} stroke={axis} strokeDasharray="3 3" />
          )}
          {points.map((label, i) => i % labelEvery === 0 && (
            <text key={i} x={x(i)} y={HEIGHT - BOTTOM + 16} textAnchor="middle" fontSize="12" fill={reference?.index === i ? INK : MUTED}>
              {label}
            </text>
          ))}
          <text x={(LEFT + WIDTH - RIGHT) / 2} y={HEIGHT - 8} textAnchor="middle" fontSize="12" fill={INK}>{xLabel}</text>
          <text x={14} y={(TOP + HEIGHT - BOTTOM) / 2} textAnchor="middle" fontSize="12" fill={INK} transform={`rotate(-90 14 ${(TOP + HEIGHT - BOTTOM) / 2})`}>{yLabel}</text>
          {series.map(s => s.range && (
            <polygon key={s.name} fill={s.color} opacity="0.12" points={[
              ...s.range[0].map((v, i) => `${x(i)},${y(v)}`),
              ...s.range[1].map((v, i) => `${x(i)},${y(v)}`).reverse(),
            ].join(" ")} />
          ))}
          {hovered !== null && <line data-live x1={x(hovered)} x2={x(hovered)} y1={TOP} y2={HEIGHT - BOTTOM} stroke={MUTED} />}
          {series.map(s => (
            <g key={s.name}>
              <path d={path(s.values)} fill="none" stroke={s.color} strokeWidth="2" strokeLinejoin="round" strokeDasharray={s.dashed ? "6 4" : undefined} />
              {s.values.map((v, i) => v !== null && ((points.length <= 20 && !s.unmarked) || hovered === i) && (
                <circle key={i} cx={x(i)} cy={y(v)} r={hovered === i ? 5.5 : 4} fill={s.color} stroke={surface} strokeWidth="2" />
              ))}
            </g>
          ))}
        </svg>
        {hovered !== null && (
          <div
            role="status"
            className="absolute top-1 pointer-events-none rounded border border-border bg-popover px-2 py-1 text-xs shadow-md whitespace-nowrap"
            style={x(hovered) > WIDTH / 2 ? { right: `${(1 - x(hovered) / WIDTH) * 100 + 2}%` } : { left: `${(x(hovered) / WIDTH) * 100 + 2}%` }}
          >
            <div className="text-muted-foreground">{points[hovered]}</div>
            {series.map(s => (
              <div key={s.name} className="flex items-center gap-1.5">
                <span className="inline-block w-2 h-2 rounded-full" style={{ backgroundColor: s.color }} />
                {s.name}: <span className="font-medium">{s.values[hovered] === null ? "–" : format(s.values[hovered]!)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
      {reference && <p className="text-xs text-muted-foreground">Dashed vertical line: {reference.label}.</p>}
    </ChartFrame>
  );
};
