import { useRef, useState } from "react";
import { useWidth } from "@/hooks/useWidth";
import { shade, useChartColors } from "@/lib/chartColors";
import { columnLabel, percent } from "@/lib/evaluation";
import { bestLayer, describeProperty, isKnown, knowledge, layerName, layerTable, type Probe } from "@/lib/probe";
import { ChartFrame } from "./ChartFrame";

interface LayerMapProps {
  probe: Probe;
  selected: number;
  onSelect: (property: number) => void;
  filename: string;
}

const LEFT = 112;
const RIGHT = 74;
const ROW = 26;
const TOP = 8;
const BOTTOM = 34;

/** A row per property and a column per layer: the stronger the colour, the better it can be read there. */
export const LayerMap = ({ probe, selected, onSelect, filename }: LayerMapProps) => {
  const colors = useChartColors();
  const svgRef = useRef<SVGSVGElement>(null);
  const [frameRef, frameWidth] = useWidth(640);
  const [hovered, setHovered] = useState<[number, number] | null>(null);
  const count = probe.layer_count;
  const width = Math.max(LEFT + RIGHT + count * 9, Math.min(740, frameWidth));
  const cell = (width - LEFT - RIGHT) / count;
  const height = TOP + probe.properties.length * ROW + BOTTOM;
  const labelEvery = Math.ceil(24 / cell);

  const describe = (p: number, layer: number) => {
    const property = probe.properties[p];
    const { score } = property.layers[layer];
    const name = `${columnLabel(property.name)}, ${layerName(layer)}: `;
    if (score <= property.chance) return `${name}no more than chance`;
    return name + (property.values ? `${percent(score, 0)} right` : `${percent(score, 0)} of the differences explained`);
  };

  return (
    <ChartFrame title="What can be read from each layer" svgRef={svgRef} filename={filename} data={() => layerTable(probe)} help={
      <>
        <p>A model works in layers, and each one changes what the one before gave it. For every layer, a simple classifier tries to tell a property of the clip from the layer's output alone. If it succeeds, the layer holds that information in an easily readable form.</p>
        <p>The colour goes from guessing (0%) to always right (100%). An empty cell means that chance can do as well: the same was tried with shuffled labels.</p>
        <p>"In" is what the first layer is given. Click a row for its exact course.</p>
        <p>That something can be read doesn't mean that the model uses it for its answer.</p>
      </>
    }>
      <div ref={frameRef} className="overflow-x-auto">
        <svg ref={svgRef} viewBox={`0 0 ${width} ${height}`} width={width} height={height} role="group" aria-label="What can be read from each layer" onPointerLeave={() => setHovered(null)}>
          {probe.properties.map((property, p) => {
            const best = bestLayer(property);
            const isSelected = p === selected;
            const y = TOP + p * ROW;
            const result = isKnown(property) ? `${percent(property.layers[best].score, 0)} at ${best === 0 ? "in" : best}` : "–";
            return (
              <g key={property.name} role="button" tabIndex={0} aria-pressed={isSelected} aria-label={`${columnLabel(property.name)} ${result}. ${describeProperty(property)}`}
                className="cursor-pointer outline-none focus-visible:[&>rect:first-child]:stroke-foreground"
                onClick={() => onSelect(p)}
                onKeyDown={event => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); onSelect(p); } }}
              >
                <rect x={1} y={y + 1} width={width - 2} height={ROW - 2} rx="3" fill={isSelected ? colors.grid : colors.surface} stroke={isSelected ? colors.emphasis : colors.surface} />
                <text x={LEFT - 8} y={y + ROW / 2 + 4} textAnchor="end" fontSize="12" fontWeight={isSelected ? 600 : 400} fill={colors.ink}>{`${columnLabel(property.name)} `}</text>
                {property.layers.map(({ score }, layer) => (
                  <rect key={layer} x={LEFT + layer * cell + 1} y={y + 4} width={cell - 2} height={ROW - 8} rx="2"
                    fill={score > property.chance ? shade(colors, knowledge(property, score)) : colors.surface}
                    stroke={hovered?.[0] === p && hovered[1] === layer ? colors.emphasis : score > property.chance ? "none" : colors.grid}
                    onPointerEnter={() => setHovered([p, layer])} />
                ))}
                <text x={width - RIGHT + 8} y={y + ROW / 2 + 4} fontSize="12" fill={colors.ink}>{result}</text>
              </g>
            );
          })}
          {Array.from({ length: count }, (_, layer) => layer % labelEvery === 0 && (
            <text key={layer} x={LEFT + (layer + 0.5) * cell} y={height - BOTTOM + 15} textAnchor="middle" fontSize="12" fill={colors.muted}>{layer === 0 ? "in" : layer}</text>
          ))}
          <text x={LEFT + (count * cell) / 2} y={height - 4} textAnchor="middle" fontSize="12" fill={colors.ink}>Layer</text>
          <text x={width - RIGHT + 8} y={height - BOTTOM + 15} fontSize="12" fill={colors.muted}>Best</text>
        </svg>
      </div>
      <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span className="flex items-center gap-1.5">
          Guessing
          <span className="h-2.5 w-24 rounded" style={{ background: `linear-gradient(to right, ${colors.sequential.join(", ")})` }} aria-hidden />
          Always right
        </span>
        <span>{hovered ? describe(...hovered) : "Click a row to look closer."}</span>
      </div>
    </ChartFrame>
  );
};
