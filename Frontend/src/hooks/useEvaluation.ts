import { useEffect, useState } from "react";
import { getJson } from "@/lib/api";
import { evaluationPath, type Evaluation } from "@/lib/evaluation";

/** Results of a model on a dataset; asked for again whenever `version` changes. */
export function useEvaluation(model: string | null, dataset: string, version: unknown = 0) {
  const [state, setState] = useState<{ key: string; evaluation: Evaluation | null; error: string | null }>(
    { key: "", evaluation: null, error: null });
  const key = `${model} ${dataset}`;

  useEffect(() => {
    if (!model || dataset === "custom") return;
    const controller = new AbortController();
    getJson<Evaluation>(evaluationPath(model, dataset), controller.signal)
      .then(evaluation => {
        if (!controller.signal.aborted) setState({ key, evaluation, error: null });
      })
      .catch(err => {
        if (controller.signal.aborted) return;
        console.error("Failed to load the evaluation:", err);
        setState({ key, evaluation: null, error: err instanceof Error ? err.message : "Unknown error" });
      });
    return () => controller.abort();
  }, [model, dataset, key, version]);

  // Results of another model or dataset are never shown for this one
  return state.key === key ? { evaluation: state.evaluation, error: state.error } : { evaluation: null, error: null };
}
