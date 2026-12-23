import { Volume2 } from "lucide-react";
import type { SpokenWord } from "@/hooks/useWords";

interface WordStripProps {
  words: SpokenWord[];
  selected: number | null;
  onSelect: (index: number | null) => void;
  onPlay: (start: number, end: number) => void;
}

/** The transcript as buttons: a word plays its audio and becomes the one that is explained. */
export const WordStrip = ({ words, selected, onSelect, onPlay }: WordStripProps) => {
  const word = selected !== null ? words[selected] : undefined;
  return (
    <div className="border-b border-border bg-card px-3 py-2 space-y-1">
      <div className="flex flex-wrap items-center gap-1 max-h-24 overflow-auto" role="group" aria-label="Words of the transcript">
        <button
          type="button"
          aria-pressed={selected === null}
          className={`px-1.5 py-0.5 rounded text-[11px] border ${selected === null ? "border-primary bg-primary/10 text-primary" : "border-border text-muted-foreground hover:bg-muted"}`}
          onClick={() => onSelect(null)}
        >
          Whole transcript
        </button>
        {words.map((w, i) => (
          <button
            key={i}
            type="button"
            aria-pressed={selected === i}
            title={`Play ${w.timestamp[0].toFixed(2)}–${w.timestamp[1].toFixed(2)} s and explain this word`}
            className={`px-1 py-0.5 rounded text-xs border ${selected === i ? "border-primary bg-primary text-primary-foreground" : "border-transparent hover:border-border hover:bg-muted"}`}
            onClick={() => { onSelect(i); onPlay(...w.timestamp); }}
          >
            {w.text}
          </button>
        ))}
      </div>
      <p className="text-[11px] text-muted-foreground">
        {word ? (
          <>
            <Volume2 className="inline h-3 w-3 mr-1" />
            {word.timestamp[0].toFixed(2)}–{word.timestamp[1].toFixed(2)} s. Saliency explains this word, and its row is marked under Attention.
          </>
        ) : "Click a word to hear it and to see what it is based on."}
      </p>
    </div>
  );
};
