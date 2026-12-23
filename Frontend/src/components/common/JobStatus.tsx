import { useEffect, useState } from "react";
import { Loader2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { timeLeft } from "@/lib/jobs";

interface JobStatusProps {
  label: string;
  /** Steps finished, for jobs that consist of steps */
  done?: number;
  total?: number;
  onCancel?: () => void;
  cancelLabel?: string;
  className?: string;
}

/** What a long job is doing, how far it is, and a way to stop it. Mount it when the job starts. */
export const JobStatus = ({ label, done, total, onCancel, cancelLabel = "Cancel", className = "" }: JobStatusProps) => {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const started = Date.now();
    const timer = setInterval(() => setSeconds((Date.now() - started) / 1000), 500);
    return () => clearInterval(timer);
  }, []);
  // Judged from the first step on: before it, the model may have to be loaded
  const [atStart] = useState(done ?? 0);
  const [first, setFirst] = useState<{ done: number; seconds: number } | null>(null);
  if (first === null && done !== undefined && done > atStart) setFirst({ done, seconds });
  const hasSteps = done !== undefined && total !== undefined && total > 0;
  const left = hasSteps && first ? timeLeft(done, total, seconds - first.seconds, first.done) : null;

  return (
    <div className={`space-y-1.5 rounded border border-border bg-muted/40 p-2 text-xs ${className}`}>
      <div className="flex items-center gap-2">
        <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-primary" aria-hidden />
        <span className="flex-1" role="status">{label}</span>
        <span className="tabular-nums text-muted-foreground">
          {hasSteps && `${done} of ${total}`}
          {hasSteps && left && ` · ${left}`}
          {!hasSteps && seconds >= 2 && `${Math.floor(seconds)} s`}
        </span>
        {onCancel && <Button size="sm" variant="outline" className="h-6" aria-label={`${cancelLabel}: ${label}`} onClick={onCancel}>{cancelLabel}</Button>}
      </div>
      {hasSteps && <Progress value={(done / total) * 100} className="h-1.5" aria-label={label} />}
    </div>
  );
};
