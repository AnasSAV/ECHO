import { useState } from "react";
import { Check, X } from "lucide-react";
import { Button } from "@/components/ui/button";
import { percent, type EmotionResult, type Evaluation, type TranscriptResult } from "@/lib/evaluation";

interface FileResultsProps {
  task: Evaluation["task"];
  files: (TranscriptResult | EmotionResult)[];
  onSelect?: (filename: string) => void;
  selected?: string | null;
  /** Rows shown before "Show more" */
  limit?: number;
}

const LONGEST = 300;

/** A model that repeats itself can write thousands of words */
const Shortened = ({ text }: { text: string }) => {
  const cut = text.length > LONGEST ? text.lastIndexOf(" ", LONGEST) : -1;
  if (cut <= 0) return <>{text}</>;
  return <>{text.slice(0, cut)} <i className="text-muted-foreground">… and {text.slice(cut).trim().split(/\s+/).length} more words</i></>;
};

/** Files in the order given, with what the model got wrong. */
export const FileResults = ({ task, files, onSelect, selected, limit = 15 }: FileResultsProps) => {
  const [shown, setShown] = useState(limit);
  const name = (filename: string) => onSelect
    ? <button className="font-mono text-left text-primary hover:underline" onClick={() => onSelect(filename)}>{filename}</button>
    : <span className="font-mono">{filename}</span>;

  return (
    <div className="space-y-2">
      <table className="w-full text-xs">
        <thead>
          <tr className="text-left text-muted-foreground border-b border-border">
            <th className="font-medium py-1 pr-3">File</th>
            {task === "transcription" ? (
              <>
                <th className="font-medium pr-3 text-right">WER</th>
                <th className="font-medium pr-3">Reference</th>
                <th className="font-medium">Predicted</th>
              </>
            ) : (
              <>
                <th className="font-medium pr-3">Result</th>
                <th className="font-medium pr-3">Label</th>
                <th className="font-medium pr-3">Predicted</th>
                <th className="font-medium text-right">Confidence</th>
              </>
            )}
          </tr>
        </thead>
        <tbody>
          {files.slice(0, shown).map(file => (
            <tr key={file.filename} className={`border-b border-border align-top ${selected === file.filename ? "bg-blue-50" : ""}`}>
              <td className="py-1 pr-3">{name(file.filename)}</td>
              {"word_error_rate" in file ? (
                <>
                  <td className="pr-3 py-1 text-right tabular-nums">{percent(file.word_error_rate, 0)}</td>
                  <td className="pr-3 py-1">{file.reference}</td>
                  <td className="py-1">{file.predicted.trim() ? <Shortened text={file.predicted.trim()} /> : <i className="text-muted-foreground">nothing</i>}</td>
                </>
              ) : (
                <>
                  <td className="pr-3 py-1 whitespace-nowrap">
                    {file.correct
                      ? <span className="text-green-800"><Check className="inline h-3 w-3" /> Correct</span>
                      : <span className="text-red-700"><X className="inline h-3 w-3" /> Wrong</span>}
                  </td>
                  <td className="pr-3 py-1">{file.reference}</td>
                  <td className="pr-3 py-1">{file.predicted}</td>
                  <td className="py-1 text-right tabular-nums">{percent(file.confidence, 0)}</td>
                </>
              )}
            </tr>
          ))}
        </tbody>
      </table>
      {files.length > shown && (
        <Button size="sm" variant="outline" className="h-6 text-xs print:hidden" onClick={() => setShown(shown + 50)}>
          Show more ({files.length - shown} left)
        </Button>
      )}
    </div>
  );
};
