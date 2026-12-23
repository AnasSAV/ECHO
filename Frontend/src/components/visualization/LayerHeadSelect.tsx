import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

interface LayerHeadSelectProps {
  layers: number;
  heads: number;
  layer: number;
  head: number;
  onLayerChange: (layer: number) => void;
  onHeadChange: (head: number) => void;
}

const Choice = ({ name, count, value, onChange }: { name: string; count: number; value: number; onChange: (value: number) => void }) => (
  <div>
    <span className="text-xs font-medium">{name}</span>
    <Select value={String(value)} onValueChange={v => onChange(Number(v))}>
      <SelectTrigger className="h-8 text-xs" aria-label={name}><SelectValue /></SelectTrigger>
      <SelectContent>
        {Array.from({ length: count }, (_, i) => <SelectItem key={i} value={String(i)}>{name} {i}</SelectItem>)}
      </SelectContent>
    </Select>
  </div>
);

export const LayerHeadSelect = ({ layers, heads, layer, head, onLayerChange, onHeadChange }: LayerHeadSelectProps) => (
  <div className="grid grid-cols-2 gap-4">
    <Choice name="Layer" count={layers} value={layer} onChange={onLayerChange} />
    <Choice name="Head" count={heads} value={head} onChange={onHeadChange} />
  </div>
);
