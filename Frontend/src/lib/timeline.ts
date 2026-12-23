import type { AttentionData, EmotionAttentionData } from "./attention";
import type { SaliencyData } from "./saliency";

/** A stretch of the clip with one value. */
export interface Span {
  start: number;
  end: number;
  value: number;
}

export const saliencySpans = (data: SaliencyData): Span[] => data.segments
  .map(segment => ({ start: segment.start_time, end: segment.end_time, value: segment.intensity }));

/** Both kinds of model, as the share of the head's attention that each moment gets. */
export function attentionSpans(data: AttentionData | EmotionAttentionData): Span[] {
  if ("received" in data) return data.received.map((value, i) => ({ start: data.times[i], end: data.times[i + 1], value }));
  const points = data.timestamp_attention;
  return points.map(({ time, attention }, i) => ({ start: time, end: points[i + 1]?.time ?? data.analysed_duration, value: attention }));
}

/** Later spans win where two touch. */
export function spanAt<T extends { start: number; end: number }>(spans: T[], time: number): T | undefined {
  return [...spans].reverse().find(span => time >= span.start && time <= span.end);
}

/** Round times for the axis, with room for about 60 pixels each. */
export function timeTicks(duration: number, width: number): number[] {
  if (!(duration > 0)) return [0];
  const step = [0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600].find(s => (s / duration) * width >= 60) ?? duration;
  return Array.from({ length: Math.floor(duration / step + 1e-9) + 1 }, (_, i) => Number((i * step).toFixed(1)));
}

export interface TimedWord {
  text: string;
  timestamp: [number, number];
}

export interface PlacedWord {
  index: number;
  text: string;
  x: number;
  width: number;
}

/** Words cut to the room they have; a word without room for two letters is only a box. */
export function placeWords(words: TimedWord[], duration: number, width: number, letterWidth = 7): PlacedWord[] {
  return words.map(({ text, timestamp: [start, end] }, index) => {
    const x = (start / duration) * width;
    const boxWidth = Math.max(2, ((Math.min(end, duration) - start) / duration) * width);
    const letters = Math.floor((boxWidth - 4) / letterWidth);
    const word = text.trim();
    const shown = word.length <= letters ? word : letters >= 3 ? `${word.slice(0, letters - 1)}…` : "";
    return { index, text: shown, x, width: boxWidth };
  });
}
