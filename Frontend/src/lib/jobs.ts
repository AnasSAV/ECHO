/** Rough time that is left, judged by the steps made in `seconds`. A job may have been continued at `doneBefore`. Null while there is too little to judge by. */
export function timeLeft(done: number, total: number, seconds: number, doneBefore = 0): string | null {
  const steps = done - doneBefore;
  if (steps < 2 || seconds < 2 || done >= total) return null;
  const left = (seconds / steps) * (total - done);
  return left < 60 ? `about ${Math.max(5, Math.ceil(left / 5) * 5)} s left` : `about ${Math.round(left / 60)} min left`;
}

/**
 * Calls `work` with the items a few at a time, reporting how many are done after each call.
 * Stops without an error when the signal is aborted.
 */
export async function inChunks<T>(
  items: T[], size: number, signal: AbortSignal,
  work: (chunk: T[]) => Promise<unknown>, onProgress: (done: number) => void,
): Promise<void> {
  for (let start = 0; start < items.length && !signal.aborted; start += size) {
    await work(items.slice(start, start + size));
    if (!signal.aborted) onProgress(Math.min(items.length, start + size));
  }
}
