/**
 * What charts show, as numbers and as sentences, for questions about them. The assistant's small language model judges
 * numbers badly, so the comparisons that people would make with their eyes are made here.
 */
import { Children, isValidElement, type ReactNode } from "react";
import type { Wav2Vec2Prediction, WhisperPrediction } from "@/types/api";
import type { Analysis } from "./analysis";
import type { AttentionData, EmotionAttentionData } from "./attention";
import { loudness } from "./audioSamples";
import type { Table } from "./exports";
import type { Coloring } from "./plotColors";
import type { Span, TimedWord } from "./timeline";
import { diffWords } from "./wordDiff";

export interface ChartNumbers extends Table {
  /** What it comes to, in plain sentences */
  about: string;
}

/** The words of an explanation that is written as JSX. */
export function textOf(node: ReactNode): string {
  const parts = Children.toArray(node).map(part => {
    if (!isValidElement<{ children?: ReactNode }>(part)) return String(part);
    const text = textOf(part.props.children);
    return part.type === "p" ? ` ${text} ` : text;
  });
  return parts.join("").replace(/\s+/g, " ").trim();
}

const rounded = (value: number, decimals = 1) => Number(value.toFixed(decimals));
const share = (value: number, decimals = 1) => rounded(value * 100, decimals);

// --- One clip ---

/** What falls between two moments of values that hold for spans: saliency is a height at each moment, attention an amount for the span */
const within = (spans: Span[], from: number, to: number, isAmount: boolean) => spans.reduce((sum, { start, end, value }) =>
  sum + (end > start ? value * Math.max(0, Math.min(end, to) - Math.max(start, from)) / (isAmount ? end - start : 1) : 0), 0);

/** With more words than this, the clip is cut into even pieces */
const MOST_PIECES = 50;
const SHORTEST_PAUSE = 0.15; // seconds

function pieces(duration: number, words: TimedWord[] | null): { from: number; to: number; text: string | null }[] {
  const spoken = (words ?? []).filter(({ timestamp: [start] }) => start < duration);
  const byWord: { from: number; to: number; text: string | null }[] = [];
  let at = 0;
  for (const { text, timestamp: [start, end] } of spoken) {
    if (start - at > SHORTEST_PAUSE) byWord.push({ from: at, to: start, text: null });
    at = Math.min(duration, Math.max(at, end));
    byWord.push({ from: start, to: Math.min(duration, end), text: text.trim() });
  }
  if (duration - at > SHORTEST_PAUSE) byWord.push({ from: at, to: duration, text: null });
  if (spoken.length > 0 && byWord.length <= MOST_PIECES) return byWord;
  const count = Math.min(30, Math.max(5, Math.round(duration / 0.2)));
  return Array.from({ length: count }, (_, i) => {
    const from = (i * duration) / count, to = ((i + 1) * duration) / count;
    return { from, to, text: spoken.filter(({ timestamp: [start, end] }) => (start + end) / 2 >= from && (start + end) / 2 < to).map(word => word.text.trim()).join(" ") || null };
  });
}

interface TimelineParts {
  duration: number;
  samples: Float32Array | null;
  /** Null as long as they aren't known */
  words: TimedWord[] | null;
  /** Whether the model writes words at all */
  hasWords: boolean;
  saliency: Span[] | null;
  attention: Span[] | null;
}

/** The rows of the timeline, word by word and pause by pause; without words in even pieces. */
export function timelineNumbers({ duration, samples, words, hasWords, saliency, attention }: TimelineParts): ChartNumbers {
  const parts = pieces(duration, words);
  const sound = samples && loudness(samples, Math.max(1, Math.round(duration * 50)));
  const loud = parts.map(({ from, to }) => {
    const shown = sound?.slice(Math.floor(from * 50), Math.max(Math.floor(from * 50) + 1, Math.ceil(to * 50))) ?? [];
    return shown.length > 0 ? shown.reduce((sum, value) => sum + value, 0) / shown.length : null;
  });
  const part = (spans: Span[] | null, isAmount: boolean) => {
    const total = within(spans ?? [], 0, duration, isAmount);
    return parts.map(({ from, to }) => (spans && total > 0 ? within(spans, from, to, isAmount) / total : null));
  };
  const important = part(saliency, false), listened = part(attention, true);

  const facts: string[] = [];
  const name = (i: number) => `${parts[i].from.toFixed(2)}–${parts[i].to.toFixed(2)} s${parts[i].text ? ` (“${parts[i].text}”)` : words ? " (no word)" : ""}`;
  const compare = (values: (number | null)[], what: string) => {
    const known = values.map((value, i) => ({ value: value ?? 0, i }));
    if (values.every(value => value === null)) return;
    const [first, second] = [...known].sort((a, b) => b.value - a.value);
    facts.push(`Most ${what} falls on ${name(first.i)} with ${share(first.value)}% of all${second ? `, then ${name(second.i)} with ${share(second.value)}%` : ""}.`);
    const isSpeech = (i: number) => parts[i].text !== null;
    if (words?.length && parts.some((_, i) => !isSpeech(i))) {
      const onSpeech = known.filter(({ i }) => isSpeech(i)).reduce((sum, { value }) => sum + value, 0);
      const time = parts.filter(({ text }) => text !== null).reduce((sum, { from, to }) => sum + to - from, 0) / duration;
      facts.push(`The words get ${share(onSpeech)}% of the ${what} and take up ${share(time)}% of the time, so the ${what} is ${
        onSpeech > time + 0.1 ? "mostly on speech" : onSpeech < time - 0.1 ? "more on pauses than on speech, which is a reason to distrust it" : "spread over speech and pauses alike"}.`);
    }
  };
  compare(important, "saliency");
  compare(listened, "attention");
  const loudest = loud.indexOf(Math.max(...loud.map(value => value ?? 0)));
  if (sound) facts.push(`The loudest part is ${name(loudest)}.`);
  const missing = [hasWords && !words && "the words", !saliency && "the saliency", !attention && "the attention"].filter(Boolean);
  if (missing.length > 0) facts.push(`Not worked out yet, so nothing can be said about it: ${missing.join(", ")}. Add the chart again when it is complete.`);
  facts.push("Whether the model's output for the clip is right is not in this chart; it has to be looked up.");
  // Without the columns that are empty: they would look as if there was nothing
  const columns: [string, (string | number | null)[]][] = [
    ["from (s)", parts.map(({ from }) => rounded(from, 2))], ["to (s)", parts.map(({ to }) => rounded(to, 2))],
    ...(words ? [["words", parts.map(({ text }) => text ?? "(none)")] as [string, string[]]] : []),
    ...([["loudness (% of the loudest moment)", loud, samples], ["share of all saliency (%)", important, saliency], ["share of all attention (%)", listened, attention]] as const)
      .filter(([, , isKnown]) => isKnown).map(([title, values]): [string, (number | null)[]] => [title, values.map(value => (value === null ? null : share(value)))]),
  ];
  return {
    columns: columns.map(([title]) => title),
    rows: parts.map((_, i) => columns.map(([, values]) => values[i])),
    about: facts.join(" "),
  };
}

/** The matrix of a transcription model, one row for each word. */
export function wordAttentionNumbers({ word_chunks: words, attention_pairs: pairs, start_token_attention: start, layer, head }: AttentionData): ChartNumbers {
  const links = pairs.filter(pair => pair.from_index !== pair.to_index).sort((a, b) => b.attention_weight - a.attention_weight);
  const mean = (values: number[]) => values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  const own = words.map((_, i) => pairs.find(pair => pair.from_index === i && pair.to_index === i)?.attention_weight ?? 0);
  const before = words.map((_, i) => links.filter(pair => pair.from_index === i && pair.to_index === i - 1)[0]?.attention_weight ?? 0);
  return {
    columns: ["word number", "word", "to the start of the transcript (%)", "to itself (%)", "other word it looks at most", "to that word (%)"],
    rows: words.map(({ text }, i) => {
      const strongest = links.find(pair => pair.from_index === i);
      return [i + 1, text.trim(), share(start[i]), share(own[i]), strongest ? strongest.to_word.trim() : null, strongest ? share(strongest.attention_weight) : null];
    }),
    about: `This is layer ${layer}, head ${head}. On average a word gives ${share(mean(start))}% of its attention to the start of the transcript, ${share(mean(own))}% to itself and ${
      share(mean(before.slice(1)))}% to the word just before it. ${links.length > 0 ? `The strongest links between two different words: ${
      links.slice(0, 5).map(pair => `“${pair.from_word.trim()}” looks at “${pair.to_word.trim()}” with ${share(pair.attention_weight)}%`).join(", ")}.` : ""}`,
  };
}

/** The matrix of an emotion model, one row for each moment. */
export function momentAttentionNumbers({ matrix, times, received, layer, head }: EmotionAttentionData): ChartNumbers {
  const count = matrix.length;
  const span = (i: number) => `${times[i].toFixed(2)}–${times[i + 1].toFixed(2)} s`;
  const near = matrix.reduce((sum, row, r) => sum + row.slice(Math.max(0, r - 1), r + 2).reduce((a, b) => a + b, 0), 0) / count;
  const nearIfEven = (3 * count - 2) / count ** 2;
  const favourite = received.indexOf(Math.max(...received));
  return {
    columns: ["moment", "looks most at", "with (%)", "received from the whole clip on average (%)"],
    rows: matrix.map((row, r) => {
      const most = row.indexOf(Math.max(...row));
      return [span(r), span(most), share(row[most]), share(received[r])];
    }),
    about: `This is layer ${layer}, head ${head}, with ${count} moments. Each moment gives ${share(near)}% of its attention to itself and its direct neighbours, ${
      near > 3 * nearIfEven ? "far more than" : near > 1.5 * nearIfEven ? "more than" : "about as much as"} the ${share(nearIfEven)}% of an even spread. The moment that the whole clip looks at most is ${
      span(favourite)}, with ${share(received[favourite])}% on average; an even spread would give every moment ${share(1 / count)}%.`,
  };
}

/** What two models, or a model before and after a change, make of the same clip. */
export function outputsNumbers(names: [string, string], outputs: [Wav2Vec2Prediction | WhisperPrediction, Wav2Vec2Prediction | WhisperPrediction]): ChartNumbers {
  const [first, second] = outputs;
  if ("probabilities" in first && "probabilities" in second) {
    const label = first.ground_truth_emotion;
    return {
      columns: ["emotion", ...names.map(name => `${name} (%)`), "difference (points)"],
      rows: Object.keys(first.probabilities).sort((a, b) => first.probabilities[b] - first.probabilities[a]).map(emotion => {
        const [before, after] = [first.probabilities[emotion], second.probabilities[emotion] ?? 0].map(value => share(value));
        return [emotion, before, after, rounded(after - before)];
      }),
      about: `${names[0]} says ${first.predicted_emotion}, ${names[1]} says ${second.predicted_emotion}: ${
        first.predicted_emotion === second.predicted_emotion ? "the answer is the same" : "the answer is different"}. ${label ? `The dataset's label is ${label}.` : "There is no label to compare with."}`,
    };
  }
  const texts = outputs.map(output => ("predicted_transcript" in output ? output.predicted_transcript.trim() : output.predicted_emotion));
  const steps = diffWords(texts[0], texts[1]).filter(step => step.kind !== "equal");
  const reference = outputs.map(output => ("ground_truth" in output ? output.ground_truth : null)).find(Boolean);
  return {
    columns: ["version", "output", "word error rate (%)"],
    rows: outputs.map((output, i) => [names[i], texts[i], "word_error_rate" in output && output.word_error_rate !== null ? share(output.word_error_rate) : null]),
    about: `${steps.length === 0 ? "Both outputs have the same words." : `The outputs differ in ${steps.length} ${steps.length === 1 ? "place" : "places"}, first ${names[0]}, then ${names[1]}: ${
      steps.slice(0, 12).map(({ reference: a, predicted: b }) => (a && b ? `“${a}” against “${b}”` : a ? `“${a}” is only in ${names[0]}` : `“${b}” is only in ${names[1]}`)).join(", ")}.`} ${
      reference ? `What was really said, by the dataset: “${reference}”` : "There is no reference to compare with."}`,
  };
}

// --- The plot of a dataset ---

interface PlottedFile {
  filename: string;
  coordinates: number[];
}

const NEIGHBOURS = 5;
/** Files whose neighbours are looked up; of more, every n-th is taken */
const MOST_COMPARED = 1500;

/** Whether the colours of the plot form groups, and which files lie apart. */
export function plotNumbers(files: PlottedFile[], coloring: Coloring | null): ChartNumbers {
  const step = Math.ceil(files.length / MOST_COMPARED);
  const found = files.filter((_, i) => i % step === 0).map(file => {
    // Only the nearest few are kept, as sorting all distances would take seconds in a large plot
    const nearest: { filename: string; distance: number }[] = [];
    for (const other of files) {
      if (other === file) continue;
      let distance = 0;
      for (let axis = 0; axis < file.coordinates.length; axis++) distance += (file.coordinates[axis] - other.coordinates[axis]) ** 2;
      if (nearest.length === NEIGHBOURS && distance >= nearest[NEIGHBOURS - 1].distance) continue;
      const place = nearest.findIndex(one => one.distance > distance);
      nearest.splice(place < 0 ? nearest.length : place, 0, { filename: other.filename, distance });
      if (nearest.length > NEIGHBOURS) nearest.pop();
    }
    return { file, nearest: nearest.map(({ filename }) => filename), reach: Math.sqrt(nearest[nearest.length - 1]?.distance ?? 0) };
  });
  const usual = [...found].sort((a, b) => a.reach - b.reach)[Math.floor(found.length / 2)]?.reach || 1e-9;
  const alone = [...found].sort((a, b) => b.reach - a.reach).slice(0, 10).map(({ file, reach }) => ({ file, times: reach / usual }));
  const apart = alone.filter(({ times }) => times >= 3);
  const facts = [
    `The plot has ${files.length} files.`,
    apart.length > 0 ? `Files that lie apart from all others: ${apart.slice(0, 5).map(({ file, times }) => `${file.filename} (${rounded(times)} times as far from its neighbours as usual)`).join(", ")}.` : "No file lies far apart from all others.",
  ];
  const caution = "This is about the plot, which squeezes hundreds of numbers into two or three: the model itself may tell files apart that overlap here.";

  if (coloring?.kind === "groups") {
    const { groups, groupOf, label } = coloring;
    const sizes = groups.map((_, g) => files.filter(({ filename }) => groupOf[filename] === g).length);
    const known = sizes.reduce((sum, size) => sum + size, 0);
    // How far the nearest files go beyond chance: 0 is as if the colours were shuffled, 1 is completely apart
    const rows = groups.map(({ name }, g) => {
      const near = found.filter(({ file }) => groupOf[file.filename] === g)
        .flatMap(({ nearest }) => nearest.filter(other => other in groupOf).map(other => groupOf[other] === g));
      const same = near.filter(Boolean).length / Math.max(1, near.length), chance = known > 1 ? Math.max(0, sizes[g] - 1) / (known - 1) : 1;
      return { name, size: sizes[g], same, chance, apart: chance < 1 ? (same - chance) / (1 - chance) : 0 };
    }).filter(({ size }) => size > 0);
    const verdict = (value: number) => (value >= 0.5 ? "clearly apart from the others" : value >= 0.2 ? "partly apart, partly mixed with the others" : "mixed with the others");
    const all = rows.reduce((sum, { apart, size }) => sum + apart * size, 0) / Math.max(1, known);
    const ranked = [...rows].filter(({ size }) => size >= 5).sort((a, b) => b.apart - a.apart);
    return {
      columns: [label, "files", `of the ${NEIGHBOURS} nearest files, in the same group (%)`, "that would be by chance (%)", "in the plot, this group is"],
      rows: rows.map(({ name, size, same, chance, apart }) => [name, size, share(same), share(chance), size < 5 ? "too small to tell" : verdict(apart)]),
      about: [...facts, `The points are coloured by ${label.toLowerCase()}. Altogether the groups are ${verdict(all)
        .replace("apart from the others", "apart").replace("partly apart, partly mixed with the others", "partly apart, partly mixed").replace("mixed with the others", "mixed")}.`,
        ranked.length > 1 ? `Most apart is ${ranked[0].name}, most mixed is ${ranked[ranked.length - 1].name}.` : "", caution].filter(Boolean).join(" "),
    };
  }

  const values = coloring?.kind === "scale" ? coloring.valueOf : null;
  if (values) {
    const pairs = found.filter(({ file }) => file.filename in values).map(({ file, nearest }) => {
      const near = nearest.filter(name => name in values).map(name => values[name]);
      return [values[file.filename], near.reduce((sum, value) => sum + value, 0) / Math.max(1, near.length)];
    });
    const means = [0, 1].map(i => pairs.reduce((sum, pair) => sum + pair[i], 0) / Math.max(1, pairs.length));
    const sum = (a: number, b: number) => pairs.reduce((total, pair) => total + (pair[a] - means[a]) * (pair[b] - means[b]), 0);
    const alike = sum(0, 1) / (Math.sqrt(sum(0, 0) * sum(1, 1)) || 1);
    facts.push(`The points are coloured by ${coloring!.label.toLowerCase()}. Files next to each other have ${
      alike >= 0.5 ? "clearly similar" : alike >= 0.2 ? "somewhat similar" : "unrelated"} values (correlation with the mean of the ${NEIGHBOURS} nearest files: ${rounded(alike, 2)}).`);
  } else facts.push("All points have the same colour. With “Colour by” one sees whether files with the same label lie together.");
  return {
    columns: ["files that lie most apart", "distance to its neighbours, compared with the usual", ...(values ? [coloring!.label] : [])],
    rows: alone.map(({ file, times }) => [file.filename, `${rounded(times)} times`, ...(values ? [values[file.filename] ?? null] : [])]),
    about: [...facts, caution].join(" "),
  };
}

/** What is shown below the plot about the files that were marked in it. */
export function selectionNumbers(analysis: Analysis, marked: number): ChartNumbers {
  const about = `This is about the ${marked} files that the person marked in the plot.`;
  switch (analysis.type) {
    case "predictions": return {
      columns: ["predicted emotion", "files", "share (%)"],
      rows: Object.entries(analysis.data.emotion_counts).sort(([, a], [, b]) => b - a).map(([emotion, count]) => [emotion, count, share(analysis.data.emotion_distribution[emotion])]),
      about: `${about} The most common prediction is ${analysis.data.summary.dominant_emotion}.`,
    };
    case "common-terms": {
      const { total_words, unique_words, avg_words_per_file } = analysis.data.summary;
      return {
        columns: ["word", "times", "share of all words (%)"],
        rows: analysis.data.common_terms.slice(0, 40).map(({ term, count, percentage }) => [term, count, rounded(percentage)]),
        about: `${about} On average a file has ${rounded(avg_words_per_file)} words. Without little words such as “the”, they are ${total_words} words, ${unique_words} of them different; the shares are of these.`,
      };
    }
    case "audio-features": {
      const { avg_duration, avg_tempo } = analysis.data.summary;
      return {
        columns: ["feature", "mean", "standard deviation", "stability (0 to 1)", "score (0 to 1)"],
        rows: analysis.data.most_common_features.slice(0, 40).map(({ feature, mean, std, stability_score, prevalence_score }) =>
          [feature.replace(/_/g, " "), rounded(mean, 3), rounded(std, 3), rounded(stability_score, 2), rounded(prevalence_score, 2)]),
        about: `${about} They are ${rounded(avg_duration)} s long on average, with a tempo of ${avg_tempo.toFixed(0)} beats per minute. A feature is stable if it hardly differs between these files; the score puts large and stable ones first.`,
      };
    }
  }
}
