import type { DiffStep } from "@/types/api";

interface TranscriptDiffProps {
  steps: DiffStep[];
  /** What the two sides are called */
  referenceName?: string;
  predictedName?: string;
}

const STYLE = {
  wrong: "bg-red-50 border-red-300 text-red-900",
  missing: "bg-amber-50 border-amber-400 border-dashed text-amber-900",
  extra: "bg-blue-50 border-blue-300 text-blue-900",
};

/** Word by word comparison. Colour is never the only sign: each kind is also marked in text. */
export const TranscriptDiff = ({ steps, referenceName = "reference", predictedName = "prediction" }: TranscriptDiffProps) => {
  const count = (kind: DiffStep["kind"]) => steps.filter(step => step.kind === kind).length;
  const same = steps.every(step => step.kind === "equal");
  return (
    <div className="space-y-1.5">
      <p className="text-xs leading-6">
        {steps.map((step, i) => (
          <span key={i}>
            {step.kind === "equal" && step.reference}
            {step.kind === "wrong" && (
              <span className={`inline-block px-1 leading-5 rounded border ${STYLE.wrong}`} title={`${referenceName}: ${step.reference}, ${predictedName}: ${step.predicted}`}>
                <s className="opacity-70">{step.reference}</s> → {step.predicted}
              </span>
            )}
            {step.kind === "missing" && (
              <span className={`inline-block px-1 leading-5 rounded border ${STYLE.missing}`} title={`Only in the ${referenceName}`}>−{step.reference}</span>
            )}
            {step.kind === "extra" && (
              <span className={`inline-block px-1 leading-5 rounded border ${STYLE.extra}`} title={`Only in the ${predictedName}`}>+{step.predicted}</span>
            )}{" "}
          </span>
        ))}
      </p>
      <p className="text-[11px] text-muted-foreground">
        {same ? "Every word matches." : (
          <>
            <span className="text-red-800">{count("wrong")} wrong (<s>{referenceName}</s> → {predictedName})</span>
            {" · "}<span className="text-amber-800">{count("missing")} missing (−)</span>
            {" · "}<span className="text-blue-800">{count("extra")} extra (+)</span>
          </>
        )}{" "}
        Punctuation and capitals don't count.
      </p>
    </div>
  );
};
