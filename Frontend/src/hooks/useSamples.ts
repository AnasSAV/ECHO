import { useEffect, useState } from "react";
import { loadSamples } from "@/lib/audioSamples";

/** Samples of an audio file: null while loading, or when it can't be read. */
export function useSamples(url: string | undefined): { samples: Float32Array | null; failed: boolean } {
  const [state, setState] = useState<{ url?: string; samples: Float32Array | null; failed: boolean }>({ samples: null, failed: false });
  useEffect(() => {
    if (!url) return;
    let isCurrent = true;
    loadSamples(url)
      .then(samples => isCurrent && setState({ url, samples, failed: false }))
      .catch(error => {
        console.warn("Could not read the audio:", error);
        if (isCurrent) setState({ url, samples: null, failed: true });
      });
    return () => { isCurrent = false; };
  }, [url]);
  return url && state.url === url ? state : { samples: null, failed: false };
}
