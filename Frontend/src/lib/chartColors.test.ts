import { expect, it } from "vitest";
import { DARK_CHART, inkOnShade, LIGHT_CHART, shade } from "./chartColors";

const luminance = (rgb: number[]) => {
  const [r, g, b] = rgb.map(c => c / 255).map(c => (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
};
const parse = (color: string) => color.startsWith("#") ? [1, 3, 5].map(i => parseInt(color.slice(i, i + 2), 16)) : color.match(/\d+/g)!.map(Number);
const contrast = (a: string, b: string) => {
  const [low, high] = [luminance(parse(a)), luminance(parse(b))].sort((x, y) => x - y);
  return (high + 0.05) / (low + 0.05);
};

it.each([["light", LIGHT_CHART], ["dark", DARK_CHART]])("keeps text readable in the %s theme", (_, colors) => {
  expect(contrast(colors.ink, colors.surface)).toBeGreaterThan(7);
  expect(contrast(colors.muted, colors.surface)).toBeGreaterThan(4.5);
  for (let share = 0; share <= 1; share += 0.05) {
    expect(contrast(inkOnShade(colors, share), shade(colors, share))).toBeGreaterThan(4.5);
  }
});
