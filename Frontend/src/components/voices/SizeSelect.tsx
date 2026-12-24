import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";

interface SizeSelectProps {
  sizes: number[];
  size: number;
  onSize: (size: number) => void;
  available: number;
  label: string;
  disabled: boolean;
}

/** How many clips of the dataset to use; nothing if it has fewer than the smallest choice. */
export const SizeSelect = ({ sizes, size, onSize, available, label, disabled }: SizeSelectProps) => {
  const offered = sizes.filter((_, i) => i === 0 || sizes[i - 1] < available);
  if (offered.length < 2) return null;
  return (
    <Select value={String(size)} onValueChange={value => onSize(Number(value))} disabled={disabled}>
      <SelectTrigger className="h-7 w-44 text-xs" aria-label={label}><SelectValue /></SelectTrigger>
      <SelectContent>
        {offered.map(s => <SelectItem key={s} value={String(s)}>{available <= s ? `All ${available.toLocaleString("en")} clips` : `${s.toLocaleString("en")} clips, varied`}</SelectItem>)}
      </SelectContent>
    </Select>
  );
};
