import { useRef, useState } from "react";
import { inkOnShade, shade, useChartColors } from "@/lib/chartColors";
import { ChartFrame } from "./ChartFrame";

interface ConfusionMatrixProps {
  labels: string[];
  /** Rows are the dataset's labels, columns the predictions; numbers of files */
  counts: number[][];
  onSelect?: (reference: string, predicted: string) => void;
  selected?: { reference: string; predicted: string } | null;
  filename: string;
}

const CELL_WIDTH = 62;
const CELL_HEIGHT = 34;
const LEFT = 108;
const TOP = 44;

export const ConfusionMatrix = ({ labels, counts, onSelect, selected, filename }: ConfusionMatrixProps) => {
  const colors = useChartColors();
  const svgRef = useRef<SVGSVGElement>(null);
  const [hovered, setHovered] = useState<[number, number] | null>(null);
  const width = LEFT + labels.length * CELL_WIDTH + 4;
  const height = TOP + labels.length * CELL_HEIGHT + 4;
  const totals = counts.map(row => row.reduce((sum, n) => sum + n, 0));

  const describe = (r: number, c: number) =>
    `${counts[r][c]} of ${totals[r]} ${labels[r]} files predicted as ${labels[c]}` +
    (totals[r] ? ` (${Math.round((counts[r][c] / totals[r]) * 100)}%)` : "");

  return (
    <ChartFrame title="Confusion matrix" svgRef={svgRef} filename={filename} data={() => ({ columns: ["files with this label", ...labels.map(label => `predicted as ${label}`)], rows: counts.map((row, r) => [labels[r], ...row]) })} help={
      <>
        <p>Each row holds the files with one label; the columns are what the model answered. The outlined diagonal is right, everything else is a mix-up.</p>
        <p>A stronger colour means a larger share of the row. A column that is coloured from top to bottom is an answer the model gives too often.</p>
        {onSelect && <p>Click a cell to list its files.</p>}
      </>
    }>
      {/* Keeps its text readable on a narrow screen by scrolling */}
      <div className="overflow-x-auto">
      <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} style={{ maxWidth: width, minWidth: Math.min(width, 440) }} className="w-full h-auto" role="group" aria-label="Confusion matrix">
        <text x={LEFT + (labels.length * CELL_WIDTH) / 2} y={12} textAnchor="middle" fontSize="12" fill={colors.ink}>Predicted emotion</text>
        <text x={11} y={TOP + (labels.length * CELL_HEIGHT) / 2} textAnchor="middle" fontSize="12" fill={colors.ink} transform={`rotate(-90 11 ${TOP + (labels.length * CELL_HEIGHT) / 2})`}>Dataset's label</text>
        {labels.map((label, i) => (
          <g key={label} fontSize="12" fill={colors.ink}>
            <text x={LEFT + (i + 0.5) * CELL_WIDTH} y={TOP - 10} textAnchor="middle">{label}</text>
            <text x={LEFT - 8} y={TOP + (i + 0.5) * CELL_HEIGHT + 4} textAnchor="end">{label}</text>
          </g>
        ))}
        {counts.map((row, r) => row.map((count, c) => {
          const share = totals[r] ? count / totals[r] : 0;
          const isSelected = selected?.reference === labels[r] && selected.predicted === labels[c];
          const isHovered = hovered?.[0] === r && hovered[1] === c;
          return (
            <g
              key={`${r}-${c}`}
              role={onSelect ? "button" : undefined}
              tabIndex={onSelect ? 0 : undefined}
              aria-label={describe(r, c)}
              aria-pressed={onSelect ? isSelected : undefined}
              className={onSelect ? "cursor-pointer outline-none focus-visible:[&>rect]:stroke-foreground" : undefined}
              onClick={() => onSelect?.(labels[r], labels[c])}
              onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect?.(labels[r], labels[c]); } }}
              onPointerEnter={() => setHovered([r, c])}
              onPointerLeave={() => setHovered(null)}
            >
              <rect
                x={LEFT + c * CELL_WIDTH + 1} y={TOP + r * CELL_HEIGHT + 1} width={CELL_WIDTH - 2} height={CELL_HEIGHT - 2} rx="3"
                fill={count === 0 ? colors.surface : shade(colors, share)}
                // The diagonal holds the correct predictions
                stroke={isSelected || isHovered ? colors.emphasis : r === c ? colors.muted : colors.grid} strokeWidth={isSelected ? 2 : 1}
              />
              <text x={LEFT + (c + 0.5) * CELL_WIDTH} y={TOP + (r + 0.5) * CELL_HEIGHT + 4} textAnchor="middle" fontSize="12"
                fill={count === 0 ? colors.muted : inkOnShade(colors, share)}>
                {count}
              </text>
            </g>
          );
        }))}
      </svg>
      </div>
      <p className="text-xs text-muted-foreground min-h-4">
        {hovered ? describe(...hovered) : `Outlined diagonal: correct. Stronger colour: a larger share of the row.${onSelect ? " Click a cell to list its files." : ""}`}
      </p>
    </ChartFrame>
  );
};
