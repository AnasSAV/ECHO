import type { ColorGroup } from "@/lib/plotColors";

interface PlotLegendProps {
  label: string;
  groups: ColorGroup[];
  /** Name of the group shown on its own, if any */
  isolated: string | null;
  onIsolate: (name: string | null) => void;
}

/** Same shapes as the plot's markers. */
const MarkerIcon = ({ color, symbol }: { color: string; symbol: string }) => {
  const open = symbol.endsWith("-open");
  const style = { fill: open ? "none" : color, stroke: color, strokeWidth: open ? 2 : 0 };
  const shape = symbol.replace("-open", "");
  return (
    <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true" className="shrink-0">
      {shape === "circle" && <circle cx="6" cy="6" r="4" {...style} />}
      {shape === "square" && <rect x="2" y="2" width="8" height="8" {...style} />}
      {shape === "diamond" && <path d="M6 1 11 6 6 11 1 6Z" {...style} />}
      {shape === "cross" && <path d="M6 1V11M1 6H11" stroke={color} strokeWidth="3.5" />}
      {shape === "x" && <path d="M2 2 10 10M10 2 2 10" stroke={color} strokeWidth="3" />}
    </svg>
  );
};

/** Names the colours of the plot; choosing one fades the other points. */
export const PlotLegend = ({ label, groups, isolated, onIsolate }: PlotLegendProps) => (
  <div className="flex flex-wrap items-center gap-1 text-xs" role="group" aria-label={`Colours: ${label}`}>
    {groups.map(group => (
      <button
        key={group.name}
        type="button"
        aria-pressed={isolated === group.name}
        title={isolated === group.name ? "Show all" : `Show only ${group.name}`}
        onClick={() => onIsolate(isolated === group.name ? null : group.name)}
        className={`flex items-center gap-1 px-1.5 py-0.5 rounded border transition-opacity ${
          isolated === group.name ? "border-primary bg-primary/5" : "border-transparent hover:border-border"
        } ${isolated && isolated !== group.name ? "opacity-50" : ""}`}
      >
        <MarkerIcon color={group.color} symbol={group.symbol} />
        <span className="text-foreground">{group.name}</span>
        <span className="text-muted-foreground">{group.count}</span>
      </button>
    ))}
  </div>
);
