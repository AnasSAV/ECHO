import { useSyncExternalStore } from "react";

// The position of the player changes many times a second. It is kept outside React, so that only
// what draws it is updated and not every panel.
let position: number | null = null;
const listeners = new Set<() => void>();

/** Position in the selected clip in seconds; null when something else is loaded in the player. */
export function setPlaybackPosition(seconds: number | null) {
  if (seconds === position) return;
  position = seconds;
  listeners.forEach(listener => listener());
}

const subscribe = (listener: () => void) => {
  listeners.add(listener);
  return () => { listeners.delete(listener); };
};

export const usePlaybackPosition = () => useSyncExternalStore(subscribe, () => position);
