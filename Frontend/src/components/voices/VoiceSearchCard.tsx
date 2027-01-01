import { useEffect, useState } from "react";
import { Check, Download, X } from "lucide-react";
import { AskButton } from "@/components/assistant/AskButton";
import { HowToRead } from "@/components/common/HelpTip";
import { JobStatus } from "@/components/common/JobStatus";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { postJson } from "@/lib/api";
import { chartAttachment } from "@/lib/assistant";
import type { AudioSelection } from "@/lib/audioFiles";
import { textOf } from "@/lib/chartNumbers";
import type { DatasetRow } from "@/lib/datasetRows";
import { datasetLabel, variedSample } from "@/lib/datasets";
import { clipOf, describeSearch, exportSearch, filesOf, searchTable, type VoiceSearch } from "@/lib/voices";
import { SizeSelect } from "./SizeSelect";
import { useVoiceJob } from "./useVoiceJob";

const SIZES = [600, 2000, 20000];

interface Found extends VoiceSearch {
  clip: string;
}
const results = new Map<string, Found>();

const HELP = (
  <>
    <p>The bar shows how alike the voices are, from 0 for not at all to 1 for identical. Two people usually reach about 0.1, and clips of one person 0.4 to 0.8.</p>
    <p>The list always has a first place, also when the person isn't in the dataset at all. In a long list, some stranger will sound much alike: about 1 in 80 strangers seems like the same person when two clips are compared.</p>
  </>
);

interface VoiceSearchCardProps {
  selection: AudioSelection;
  model: string;
  dataset: string;
  rows: DatasetRow[];
  onFileSelect: (filename: string) => void;
}

/** The clips of the dataset whose voices are most like that of the selected clip. */
export const VoiceSearchCard = ({ selection, model, dataset, rows, onFileSelect }: VoiceSearchCardProps) => {
  const [size, setSize] = useState(SIZES[0]);
  const [found, setFound] = useState<Found | null>(() => results.get(dataset) ?? null);
  const { progress, error, run, stop } = useVoiceJob(model, dataset);
  const selected = clipOf(selection, dataset);
  useEffect(() => setFound(results.get(dataset) ?? null), [dataset]);

  const search = () => {
    if (!selected) return;
    const files = filesOf(variedSample(rows, size));
    void run(files, async signal => {
      const answer = { ...await postJson("/voices/search", { clip: selected.reference, dataset, files, count: 20 }, signal), clip: selected.name };
      results.set(dataset, answer);
      setFound(answer);
    });
  };
  const summary = found && describeSearch(found);
  const names = found?.matches.some(match => match.speaker !== null);

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">Find this voice</CardTitle>
        <p className="text-xs text-muted-foreground">The clips of {datasetLabel(dataset)} whose voices are most like that of the selected clip.</p>
      </CardHeader>
      <CardContent className="space-y-3 text-xs">
        <div className="flex flex-wrap items-center gap-2">
          <SizeSelect sizes={SIZES} size={size} onSize={setSize} available={rows.length} label="How many clips to search" disabled={progress !== null} />
          <Button size="sm" className="h-7 text-xs" variant={found ? "outline" : "default"} disabled={!selected || rows.length < 2 || progress !== null} onClick={search}>
            Find the voice of the selected clip
          </Button>
          {!selected && <span className="text-muted-foreground">Select a clip first.</span>}
          {found && (
            <>
              <AskButton title="Voices found" className="ml-auto" attachment={() => chartAttachment(`Voices like ${found.clip} in ${datasetLabel(dataset)}`, searchTable(found),
                `The ${found.matches.length} clips most like ${found.clip}, among ${found.searched} other clips. ${summary ?? "The dataset doesn't say who speaks."} How to read it: ${textOf(HELP)}`)} />
              <Button size="sm" variant="outline" className="h-7 text-xs" onClick={() => exportSearch(found, found.clip, dataset)}>
                <Download className="mr-1 h-3 w-3" />CSV
              </Button>
            </>
          )}
        </div>
        {progress && <JobStatus label="Listening to the voices" done={progress.done} total={progress.total} onCancel={stop} />}
        {error && <p className="text-xs text-destructive" role="alert">{error}</p>}
        {found && (
          <>
            <div className="flex flex-wrap items-center gap-2">
              <p className="min-w-0 break-words text-xs">Most like <span className="font-mono">{found.clip}</span>, among {found.searched.toLocaleString("en")} other clips{summary ? `. ${summary}` : "."}</p>
              <HowToRead chart="Voices found">
                {HELP}
                <p>Click a clip to select and hear it.</p>
              </HowToRead>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full">
                <thead>
                  <tr className="border-b border-border text-left text-muted-foreground">
                    <th className="py-1 pr-3 font-medium">Clip</th>
                    {names && <th className="pr-3 font-medium">Speaker</th>}
                    <th className="w-1/3 pr-3 font-medium">How alike</th>
                    {found.speaker !== null && <th className="font-medium">Same person</th>}
                  </tr>
                </thead>
                <tbody>
                  {found.matches.map(({ filename, alike, speaker, is_same }) => (
                    <tr key={filename} className="border-b border-border">
                      <td className="py-1 pr-3"><button className="break-all text-left font-mono text-primary hover:underline" onClick={() => onFileSelect(filename)}>{filename}</button></td>
                      {names && <td className="pr-3">{speaker ?? "–"}</td>}
                      <td className="pr-3">
                        <div className="flex items-center gap-2">
                          <div className="h-2 flex-1 rounded bg-muted" aria-hidden><div className="h-2 rounded bg-primary" style={{ width: `${Math.max(0, Math.min(1, alike)) * 100}%` }} /></div>
                          <span className="w-8 text-right tabular-nums">{alike.toFixed(2)}</span>
                        </div>
                      </td>
                      {found.speaker !== null && (
                        <td className={`whitespace-nowrap ${is_same ? "text-green-800" : "text-red-700"}`}>
                          {is_same === null ? "–" : is_same ? <><Check className="mr-1 inline h-3 w-3" />Yes</> : <><X className="mr-1 inline h-3 w-3" />No</>}
                        </td>
                      )}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
};
