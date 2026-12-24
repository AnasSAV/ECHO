import { useCallback, useEffect, useRef, useState } from "react";
import { deleteJson, getJson, postJson, type Schema } from "@/lib/api";
import { loadModels } from "@/lib/models";

type OwnModels = Schema["OwnModels"];

/** How often to look, in ms: a model that is asleep is loaded again as soon as something needs it */
const EVERY = { loading: 1000, asleep: 3000, ready: 60_000, failed: 60_000 };

/** The user's own model on the server. `onReady` is called when one that was added here can be used. */
export function useOwnModel(onReady: (id: string) => void) {
  const [answer, setAnswer] = useState<OwnModels | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isAdding, setIsAdding] = useState(false);
  const added = useRef<string | null>(null);
  const ready = useRef(onReady);
  ready.current = onReady;

  const own = answer?.model ?? null;
  const state = own?.state;

  useEffect(() => {
    let isCurrent = true;
    const look = () => getJson("/models/own").then(next => { if (isCurrent) setAnswer(next); }, () => { /* the next look may work */ });
    if (answer === null) void look();
    const timer = answer?.model || answer === null ? setInterval(look, EVERY[state ?? "ready"]) : undefined;
    return () => {
      isCurrent = false;
      clearInterval(timer);
    };
  }, [answer, state]);

  useEffect(() => {
    if (state !== "ready" || !own || added.current !== own.id) return;
    added.current = null;
    void loadModels().catch(() => {}).then(() => ready.current(own.id));
  }, [state, own]);

  const add = useCallback(async (source: string, token: string) => {
    setError(null);
    setIsAdding(true);
    try {
      const next = await postJson("/models/own", { source, token: token || null });
      added.current = next.model?.id ?? null;
      setAnswer(next);
      return true;
    } catch (e) {
      setError(e instanceof Error ? e.message : "The model could not be added");
      return false;
    } finally {
      setIsAdding(false);
    }
  }, []);

  const remove = useCallback(async () => {
    setError(null);
    added.current = null;
    try {
      setAnswer(await deleteJson("/models/own", undefined));
      await loadModels();
      return true;
    } catch (e) {
      setError(e instanceof Error ? e.message : "The model could not be removed");
      return false;
    }
  }, []);

  return { offered: answer?.offered ?? false, maxMb: answer?.max_mb ?? 0, idleMinutes: answer?.idle_minutes ?? 60, own, error, isAdding, add, remove };
}
