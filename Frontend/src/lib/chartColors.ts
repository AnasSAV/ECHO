import { createContext, useContext } from "react";
import { useTheme } from "next-themes";

/**
 * Colours of the drawings. They are values rather than CSS variables because Plotly, canvases and
 * saved images can't read variables. Each theme has its own steps, checked against its own surface
 * for contrast and for colour-blind readers; neighbours in `series` stay apart.
 */
export interface ChartColors {
  surface: string;
  ink: string;
  muted: string;
  grid: string;
  axis: string;
  /** Outline of what is hovered or selected */
  emphasis: string;
  /** Points without a value */
  none: string;
  series: string[];
  other: string;
  /** From little to much; little fades into the surface */
  sequential: [string, string, string];
  /** The same for single points, where little must still be seen */
  points: [string, string, string];
}

export const LIGHT_CHART: ChartColors = {
  surface: "#ffffff", ink: "#374151", muted: "#5b6573", grid: "#e5e7eb", axis: "#9ca3af", emphasis: "#111827", none: "#c4c4c4",
  series: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  other: "#8a8a8a",
  sequential: ["#eaf2fe", "#6aabf1", "#0e3d7e"],
  points: ["#84b9f3", "#257de0", "#0e3d7e"],
};

export const DARK_CHART: ChartColors = {
  surface: "#1f262d", ink: "#dde3ea", muted: "#a9b5c2", grid: "#38434f", axis: "#6b7a8a", emphasis: "#ffffff", none: "#56616d",
  series: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
  other: "#8593a3",
  sequential: ["#263342", "#1b64be", "#b6d5f8"],
  points: ["#1b64be", "#519ced", "#cce3fd"],
};

/** True inside pages that are made for paper, whatever the theme of the app. */
export const PaperContext = createContext(false);

export function useChartColors(): ChartColors {
  const { resolvedTheme } = useTheme();
  const onPaper = useContext(PaperContext);
  return resolvedTheme === "dark" && !onPaper ? DARK_CHART : LIGHT_CHART;
}

const channels = (hex: string) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16));

function shadeChannels({ sequential }: ChartColors, share: number): number[] {
  const at = Math.max(0, Math.min(1, share)) * 2;
  const [from, to] = at < 1 ? [sequential[0], sequential[1]] : [sequential[1], sequential[2]];
  const between = at < 1 ? at : at - 1;
  return channels(from).map((c, i) => Math.round(c + (channels(to)[i] - c) * between));
}

/** Colour of a share from 0 to 1. */
export const shade = (colors: ChartColors, share: number) => `rgb(${shadeChannels(colors, share).join(", ")})`;

const luminance = (rgb: number[]) => {
  const [r, g, b] = rgb.map(c => c / 255).map(c => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};

/** Black or white, whichever is easier to read on that shade. */
export function inkOnShade(colors: ChartColors, share: number): string {
  const l = luminance(shadeChannels(colors, share));
  return 1.05 / (l + 0.05) > (l + 0.05) / 0.05 ? "#ffffff" : "#000000";
}
