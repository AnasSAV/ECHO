import type { Schema } from "./api";
import { columnLabel } from "./evaluation";
import { downloadCsv, type Table } from "./exports";

export type Probe = Schema["Probe"];
export type ProbedProperty = Schema["ProbedProperty"];

/** From 0, no better than guessing, to 1, always right. The same scale for every property. */
export const knowledge = (property: ProbedProperty, score: number): number =>
  Math.max(0, Math.min(1, (score - property.guessing) / (1 - property.guessing)));

/** The layer from which it can be read best */
export function bestLayer({ layers }: ProbedProperty): number {
  return layers.reduce((best, layer, i) => (layer.score > layers[best].score ? i : best), 0);
}

/** More than chance explains */
export const isKnown = (property: ProbedProperty): boolean => property.layers[bestLayer(property)].score > property.chance;

/** "what goes in" is what the first layer is given: the sound after a first, simple step */
export const layerName = (layer: number): string => (layer === 0 ? "what goes into layer 1" : `layer ${layer}`);

const share = (score: number) => `${Math.round(Math.max(0, score) * 100)}%`;

/** One or two sentences about a property */
export function describeProperty(property: ProbedProperty): string {
  const label = columnLabel(property.name);
  const best = bestLayer(property);
  const { score } = property.layers[best];
  if (!isKnown(property)) return `${label}: no layer tells more than chance would.`;
  const last = property.layers[property.layers.length - 1].score;
  const measure = property.values
    ? `${share(score)} right, where guessing gives ${share(property.guessing)}`
    : `${share(score)} of the differences explained`;
  const lost = knowledge(property, score) - knowledge(property, last);
  const course = best === property.layers.length - 1 ? " It is clearest at the end."
    : lost > 0.1 ? ` By the last layer that falls to ${share(last)}.` : " Most of it is still there in the last layer.";
  return `${label} can be read best from ${layerName(best)}: ${measure}.${course}`;
}

export const probeTable = (probe: Probe): Table => ({
  columns: ["property", "measure", "layer", "score", "low", "high", "guessing", "chance", "from_length_loudness_pitch", "clips", "speakers", "new_speakers"],
  rows: probe.properties.flatMap(property => property.layers.map(({ score, low, high }, layer) => [
      property.name, property.values ? "balanced_accuracy" : "r_squared", layer, score, low, high, property.guessing, property.chance,
      property.from_sound, property.files, property.speakers, String(property.new_speakers),
    ])),
});

export function exportProbe(probe: Probe) {
  const { columns, rows } = probeTable(probe);
  downloadCsv(`layers_${probe.model}_${probe.dataset}.csv`, columns, rows);
}

/** A line per property, for reading rather than for calculating: the full table has a line per layer */
export const layerTable = (probe: Probe): Table => ({
  columns: ["property", "what the percentages are", "best layer", "at the best layer (%)", "guessing (%)", "chance reaches at most (%)", "from length, loudness and pitch alone (%)",
    "clips", "speakers", "tested on new speakers", ...Array.from({ length: probe.layer_count }, (_, layer) => (layer === 0 ? "input (%)" : `layer ${layer} (%)`))],
  rows: probe.properties.map(property => {
    const best = bestLayer(property);
    const percent = (value: number | null) => (value === null ? null : Number((value * 100).toFixed(1)));
    return [
      columnLabel(property.name), property.values ? "right answers" : "differences explained", !isKnown(property) ? "none, no better than chance" : best === 0 ? "input" : best,
      percent(property.layers[best].score), percent(property.guessing), percent(property.chance), percent(property.from_sound),
      property.files, property.speakers, property.new_speakers ? "yes" : "no", ...property.layers.map(({ score }) => percent(score)),
    ];
  }),
});
