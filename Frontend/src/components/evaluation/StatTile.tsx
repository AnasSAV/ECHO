import type { ReactNode } from "react";

export const StatTile = ({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) => (
  <div className="rounded border border-border bg-card p-2.5">
    <div className="text-[11px] text-muted-foreground">{label}</div>
    <div className="text-lg font-semibold leading-tight">{value}</div>
    {note && <div className="text-[11px] text-muted-foreground mt-0.5">{note}</div>}
  </div>
);
