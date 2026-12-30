import { useCallback, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";

export interface Size {
  width: number;
  height: number;
}
type Edge = "left" | "top" | "corner";

const STEP = 24; // pixels per press of an arrow key

/**
 * Size of a window that sits in the bottom right corner and is made larger or smaller by its left and top edge.
 * It is remembered in this browser under `key`. The window itself has to stay within the screen (max-width, max-height).
 */
export function useCornerSize(key: string, usual: Size, least: Size) {
  const [size, setSize] = useState<Size>(() => {
    try {
      const { width, height } = JSON.parse(localStorage.getItem(key) ?? "null") ?? usual;
      if (Number.isFinite(width) && Number.isFinite(height)) return { width: Math.max(least.width, width), height: Math.max(least.height, height) };
    } catch {
      // Then it starts with the usual size
    }
    return usual;
  });
  const element = useRef<HTMLElement>(null);
  const drag = useRef<{ x: number; y: number; from: Size } | null>(null);

  const save = (next: Size) => {
    setSize(next);
    try {
      localStorage.setItem(key, JSON.stringify(next));
    } catch {
      // Then it has the usual size next time
    }
  };
  /** As it is on the screen, which may be too small for the chosen size */
  const shown = (): Size => {
    const box = element.current?.getBoundingClientRect();
    return box && box.width > 0 ? { width: box.width, height: box.height } : size;
  };
  const within = useCallback((width: number, height: number): Size => ({
    width: Math.round(Math.max(least.width, Math.min(width, window.innerWidth))),
    height: Math.round(Math.max(least.height, Math.min(height, window.innerHeight))),
  }), [least]);

  /** For the element that is dragged */
  const handle = (edge: Edge) => {
    const moved = (event: PointerEvent): Size | null => {
      if (!drag.current) return null;
      const { x, y, from } = drag.current;
      return within(edge === "top" ? from.width : from.width + x - event.clientX, edge === "left" ? from.height : from.height + y - event.clientY);
    };
    const end = (event: PointerEvent) => {
      if (!drag.current) return;
      const { x, y } = drag.current;
      if (event.clientX !== x || event.clientY !== y) save(shown());
      drag.current = null;
    };
    return {
      onPointerDown: (event: PointerEvent) => {
        if (event.button !== 0) return;
        event.preventDefault(); // or it would select text
        event.currentTarget.setPointerCapture?.(event.pointerId);
        drag.current = { x: event.clientX, y: event.clientY, from: shown() };
      },
      onPointerMove: (event: PointerEvent) => {
        const next = moved(event);
        if (next) setSize(next);
      },
      onPointerUp: end,
      onPointerCancel: end,
      onDoubleClick: () => save(usual),
    };
  };

  /** For the element that is dragged, if it can be reached with the keyboard as well */
  const separator = (edge: "left" | "top") => {
    const isWidth = edge === "left";
    return {
      ...handle(edge),
      role: "separator", tabIndex: 0,
      "aria-orientation": isWidth ? "vertical" as const : "horizontal" as const,
      "aria-valuenow": Math.round(isWidth ? size.width : size.height),
      "aria-valuemin": isWidth ? least.width : least.height,
      "aria-valuemax": Math.round(isWidth ? window.innerWidth : window.innerHeight),
      onKeyDown: (event: KeyboardEvent) => {
        const change = { [isWidth ? "ArrowLeft" : "ArrowUp"]: STEP, [isWidth ? "ArrowRight" : "ArrowDown"]: -STEP }[event.key];
        if (!change) return;
        event.preventDefault();
        const { width, height } = shown();
        save(isWidth ? within(width + change, height) : within(width, height + change));
      },
    };
  };

  return { size, element, handle, separator };
}
