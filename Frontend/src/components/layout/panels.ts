import { AudioWaveform, ListMusic, ScatterChart, SlidersHorizontal } from "lucide-react";

export type PanelId = "files" | "analysis" | "details" | "embeddings";

/** On small screens, the panels in the order of the navigation at the bottom. */
export const PANELS: { id: PanelId; label: string; Icon: typeof ListMusic }[] = [
  { id: "files", label: "Files", Icon: ListMusic },
  { id: "analysis", label: "Analysis", Icon: AudioWaveform },
  { id: "details", label: "Details", Icon: SlidersHorizontal },
  { id: "embeddings", label: "Embeddings", Icon: ScatterChart },
];
