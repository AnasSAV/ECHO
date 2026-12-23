/** POST /robustness */
export interface RobustnessResult {
  reference: string;
  /** False when the clip has no label, so its own prediction for the unchanged clip is the reference */
  reference_is_label: boolean;
  points: {
    /** null is the unchanged clip */
    level: number | null;
    prediction: string;
    errors?: number | null;
    words?: number;
    word_error_rate?: number | null;
    correct?: boolean;
    probability?: number;
  }[];
}

export interface AveragePoint {
  level: number | null;
  /** Errors per word over all files, so long files count for more */
  error_rate: number | null;
  accuracy: number | null;
  probability: number | null;
}

/** One curve for several files, or null without any. */
export function averageRobustness(results: RobustnessResult[]): AveragePoint[] | null {
  if (results.length === 0) return null;
  return results[0].points.map(({ level }, i) => {
    const points = results.map(result => result.points[i]);
    const scored = points.filter(point => point.errors != null);
    const words = scored.reduce((sum, point) => sum + (point.words ?? 0), 0);
    const emotions = points.filter(point => point.probability !== undefined);
    return {
      level,
      error_rate: words > 0 ? scored.reduce((sum, point) => sum + point.errors!, 0) / words : null,
      accuracy: emotions.length > 0 ? emotions.filter(point => point.correct).length / emotions.length : null,
      probability: emotions.length > 0 ? emotions.reduce((sum, point) => sum + point.probability!, 0) / emotions.length : null,
    };
  });
}
