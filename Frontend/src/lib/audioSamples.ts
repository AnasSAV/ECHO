import { errorMessage } from "./api";

/** What the models hear: one channel at 16 kHz. */
export const SAMPLE_RATE = 16000;

const KEPT = 4;
const cache = new Map<string, Promise<Float32Array>>();

async function decode(url: string): Promise<Float32Array> {
  const response = await fetch(url, { credentials: "include" });
  if (!response.ok) throw new Error(await errorMessage(response));
  // Decoding for an offline context converts to its sample rate, and needs no permission to play
  const audio = await new OfflineAudioContext(1, 1, SAMPLE_RATE).decodeAudioData(await response.arrayBuffer());
  const mono = new Float32Array(audio.length);
  for (let c = 0; c < audio.numberOfChannels; c++) {
    const channel = audio.getChannelData(c);
    for (let i = 0; i < mono.length; i++) mono[i] += channel[i] / audio.numberOfChannels;
  }
  return mono;
}

/** Samples of an audio file. The last few stay in memory, as several drawings show the same clip. */
export function loadSamples(url: string): Promise<Float32Array> {
  const known = cache.get(url);
  if (known) return known;
  const samples = decode(url);
  cache.set(url, samples);
  samples.catch(() => cache.delete(url));
  if (cache.size > KEPT) cache.delete(cache.keys().next().value!);
  return samples;
}

/** Loudness (root mean square) of `count` equal parts, with 1 for the loudest. */
export function loudness(samples: Float32Array, count: number): number[] {
  const parts = Array.from({ length: count }, (_, i) => {
    const start = Math.floor((i * samples.length) / count);
    const end = Math.max(start + 1, Math.floor(((i + 1) * samples.length) / count));
    let sum = 0;
    for (let j = start; j < end && j < samples.length; j++) sum += samples[j] * samples[j];
    return Math.sqrt(sum / (end - start));
  });
  const loudest = Math.max(...parts, 1e-9);
  return parts.map(part => part / loudest);
}

export interface Spectrogram {
  columns: number;
  /** Frequency bands, evenly spaced from 0 to `maxFrequency` */
  rows: number;
  maxFrequency: number;
  /** Column by column, from low to high frequencies: 0 is silent, 1 the loudest */
  values: Float32Array;
}

const WINDOW = 512;
const QUIETEST_DB = -70;

/** In-place fast Fourier transform; the length must be a power of two. */
function fft(re: Float32Array, im: Float32Array) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let size = 2; size <= n; size <<= 1) {
    const angle = (-2 * Math.PI) / size;
    for (let k = 0; k < size / 2; k++) {
      const wr = Math.cos(angle * k), wi = Math.sin(angle * k);
      for (let a = k; a < n; a += size) {
        const b = a + size / 2;
        const xr = re[b] * wr - im[b] * wi, xi = re[b] * wi + im[b] * wr;
        re[b] = re[a] - xr; im[b] = im[a] - xi;
        re[a] += xr; im[a] += xi;
      }
    }
  }
}

export function spectrogram(samples: Float32Array, maxColumns = 800): Spectrogram {
  const rows = WINDOW / 2;
  const columns = Math.max(1, Math.min(maxColumns, Math.floor(samples.length / 128)));
  const hann = Float32Array.from({ length: WINDOW }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / WINDOW));
  const values = new Float32Array(columns * rows);
  const re = new Float32Array(WINDOW), im = new Float32Array(WINDOW);
  let loudest = -Infinity;
  for (let c = 0; c < columns; c++) {
    // Each column shows the moment in its middle
    const start = Math.round(((c + 0.5) * samples.length) / columns - WINDOW / 2);
    for (let i = 0; i < WINDOW; i++) {
      re[i] = (samples[start + i] ?? 0) * hann[i];
      im[i] = 0;
    }
    fft(re, im);
    for (let r = 0; r < rows; r++) {
      const db = 10 * Math.log10(re[r] * re[r] + im[r] * im[r] + 1e-12);
      values[c * rows + r] = db;
      if (db > loudest) loudest = db;
    }
  }
  for (let i = 0; i < values.length; i++) values[i] = Math.max(0, 1 - (values[i] - loudest) / QUIETEST_DB);
  return { columns, rows, maxFrequency: SAMPLE_RATE / 2, values };
}
