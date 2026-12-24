import { useEffect } from "react";
import { useSearchParams } from "react-router-dom";
import { Printer } from "lucide-react";
import { Button } from "@/components/ui/button";
import { EvaluationSummary } from "@/components/evaluation/EvaluationSummary";
import { FileResults } from "@/components/evaluation/FileResults";
import { GroupTable } from "@/components/evaluation/GroupResults";
import { useEvaluation } from "@/hooks/useEvaluation";
import { columnLabel, groupHeadline } from "@/lib/evaluation";
import { datasetLabel } from "@/lib/datasets";
import { PaperContext } from "@/lib/chartColors";
import { modelLabel } from "@/lib/models";

/** Results of a model on a dataset, laid out for paper. The browser's print dialog saves it as a PDF. */
const Report = () => {
  const [params] = useSearchParams();
  const model = params.get("model") ?? "whisper-base";
  const dataset = params.get("dataset") ?? "common-voice";
  const { evaluation, error } = useEvaluation(model, dataset);
  const title = `${modelLabel(model)} on ${datasetLabel(dataset)}`;

  // Browsers suggest the page title as the file name
  useEffect(() => {
    const before = document.title;
    document.title = `ECHO report: ${title}`;
    return () => { document.title = before; };
  }, [title]);

  if (error) return <p className="p-8 text-sm text-destructive">{error}</p>;
  if (!evaluation) return <p className="p-8 text-sm text-muted-foreground">Loading results…</p>;

  return (
    // Made for paper, so it is light in every theme
    <PaperContext.Provider value={true}>
    <main className="light min-h-screen bg-card text-foreground">
      <div className="max-w-4xl mx-auto p-8 space-y-6 print:p-0">
        <header className="flex items-start justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold">{title}</h1>
            <p className="text-xs text-muted-foreground mt-1">
              {new Date().toLocaleDateString(undefined, { dateStyle: "long" })} · {evaluation.files.length} of {evaluation.labelled_files} labelled files scored
            </p>
          </div>
          <Button size="sm" className="print:hidden" onClick={() => window.print()}>
            <Printer className="h-4 w-4 mr-2" />Print or save as PDF
          </Button>
        </header>
        {evaluation.files.length === 0 ? (
          <p className="text-sm text-muted-foreground">Nothing to report yet: open the dataset in the app first, so the model can work through it.</p>
        ) : (
          <>
            <EvaluationSummary evaluation={evaluation} />
            {evaluation.grouped.length > 0 && (
              <section className="space-y-4">
                <h2 className="text-sm font-semibold">Results by group</h2>
                {evaluation.grouped.map(split => (
                  <div key={split.column} className="space-y-1 print:break-inside-avoid">
                    <h3 className="text-xs font-medium">By {columnLabel(split.column).toLowerCase()}</h3>
                    <p className="text-xs">{groupHeadline(split)}</p>
                    <GroupTable evaluation={evaluation} split={split} />
                    {split.groups.length > 12 && <p className="hidden text-xs text-muted-foreground print:block">The first 12 of {split.groups.length} groups. The CSV file in the app has all of them.</p>}
                  </div>
                ))}
              </section>
            )}
            <section>
              <h2 className="text-sm font-semibold mb-2">
                {evaluation.task === "transcription" ? "Files with the most errors" : "Most confident mistakes"}
              </h2>
              <FileResults task={evaluation.task} limit={25}
                files={evaluation.files.filter(f => ("word_error_rate" in f ? f.word_error_rate > 0 : !f.correct)).slice(0, 25)} />
            </section>
            <footer className="text-xs text-muted-foreground border-t border-border pt-2">
              {evaluation.task === "transcription"
                ? "Word error rate: wrong, missing and extra words divided by the words of the reference, after normalising case, punctuation, numbers and spelling."
                : "Rows of the matrix are the dataset's labels, columns the predictions. Files with a label that the model has no class for are left out."}
            </footer>
          </>
        )}
      </div>
    </main>
    </PaperContext.Provider>
  );
};

export default Report;
