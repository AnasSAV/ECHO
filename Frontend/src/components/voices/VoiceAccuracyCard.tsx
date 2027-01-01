import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { AskButton } from "@/components/assistant/AskButton";
import { LineChart } from "@/components/charts/LineChart";
import { HowToRead } from "@/components/common/HelpTip";
import { JobStatus } from "@/components/common/JobStatus";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { postJson } from "@/lib/api";
import { chartAttachment } from "@/lib/assistant";
import { useChartColors } from "@/lib/chartColors";
import type { DatasetRow } from "@/lib/datasetRows";
import { datasetLabel, variedSample } from "@/lib/datasets";
import { columnLabel, percent } from "@/lib/evaluation";
import { accuracyTable, acrossLabel, describeAccuracy, exportAccuracy, filesOf, namesSpeakers, type VoiceAccuracy, type VoiceRates } from "@/lib/voices";
import { SizeSelect } from "./SizeSelect";
import { useVoiceJob } from "./useVoiceJob";

const SIZES = [600, 2000];

interface Measured {
  accuracy: VoiceAccuracy;
  failed: number;
}
const results = new Map<string, Measured>();

const GroupTable = ({ accuracy, column }: { accuracy: VoiceAccuracy; column: string }) => {
  const split = accuracy.grouped.find(s => s.column === column)!;
  const rows: { name: string; rates: VoiceRates }[] = [
    ...split.groups.map(group => ({ name: group.name, rates: group })),
    ...(split.across ? [{ name: acrossLabel(column), rates: split.across }] : []),
    { name: "All clips", rates: accuracy.overall },
  ];
  const lowest = Math.floor(Math.min(...rows.map(({ rates }) => rates.right.low)) * 10 - 1e-9) / 10;
  const place = (value: number) => `${((value - lowest) / (1 - lowest)) * 100}%`;
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-xs">
        <thead>
          <tr className="border-b border-border text-left text-muted-foreground">
            <th className="py-1 pr-3 font-medium">{columnLabel(column)}</th>
            <th className="pr-3 text-right font-medium">People</th>
            <th className="pr-3 text-right font-medium">Same recognised</th>
            <th className="pr-3 text-right font-medium">Different told apart</th>
            <th className="pr-3 text-right font-medium">Right</th>
            <th className="w-1/4 font-medium">
              <span className="flex justify-between tabular-nums"><span>{percent(lowest, 0)}</span><span className="sr-only">Range</span><span>100%</span></span>
            </th>
          </tr>
        </thead>
        <tbody>
          {rows.map(({ name, rates: { speakers, same, different, right } }, i) => {
            const text = `${percent(right.value, 0)} right, probably between ${percent(right.low, 0)} and ${percent(right.high, 0)}`;
            return (
              <tr key={name} className={`border-b border-border ${i === rows.length - 1 ? "font-medium" : ""}`}>
                <td className="py-1 pr-3">{name}</td>
                <td className="pr-3 text-right tabular-nums">{speakers}</td>
                <td className="pr-3 text-right tabular-nums">{percent(same.value, 0)}</td>
                <td className="pr-3 text-right tabular-nums">{percent(different.value, 0)}</td>
                <td className="pr-3 text-right tabular-nums">{percent(right.value, 0)}</td>
                <td>
                  <div className="relative h-4 min-w-24" role="img" aria-label={text} title={text}>
                    <div className="absolute inset-y-0 w-px bg-muted-foreground/60" style={{ left: place(accuracy.overall.right.value) }} />
                    <div className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded bg-primary/60" style={{ left: place(right.low), right: `calc(100% - ${place(right.high)})` }} />
                    <div className="absolute top-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary ring-2 ring-card" style={{ left: place(right.value) }} />
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
};

const Details = ({ accuracy, failed }: Measured) => {
  const colors = useChartColors();
  const [chosen, setChosen] = useState<string | null>(null);
  const { edges, same, different } = accuracy.scores;
  // The splits in which a person can be in several groups say the most
  const usual = accuracy.grouped.find(split => split.across) ?? accuracy.grouped[0];
  const column = accuracy.grouped.find(split => split.column === chosen)?.column ?? usual?.column;
  return (
    <>
      <p className="text-xs" role="status">{describeAccuracy(accuracy)}</p>
      <LineChart
        title="How alike two clips are" filename={`voices_${accuracy.dataset}`}
        points={same.map((_, i) => ((edges[i] + edges[i + 1]) / 2).toFixed(2))}
        xLabel="How alike the voices are" yLabel="Share of the pairs" format={value => percent(value, 0)}
        series={[
          { name: "Same person", color: colors.series[0], values: same, unmarked: true },
          { name: "Different people", color: colors.series[1], values: different, unmarked: true, dashed: true },
        ]}
        help={
          <>
            <p>Every clip is compared with every other. The further apart the two hills are, the better people can be told apart; where they overlap, mistakes happen.</p>
            <p>Each line adds up to 100%, although there are many more pairs of different people.</p>
          </>
        }
      />
      {column && (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <span>Split by</span>
            <Select value={column} onValueChange={setChosen}>
              <SelectTrigger className="h-7 w-48 text-xs" aria-label="Split the accuracy by"><SelectValue /></SelectTrigger>
              <SelectContent>{accuracy.grouped.map(split => <SelectItem key={split.column} value={split.column}>{columnLabel(split.column)}</SelectItem>)}</SelectContent>
            </Select>
            <HowToRead chart="Voices by group">
              <p>Both clips of a pair are from the group. "Right" is the average of the two columns before it, so guessing gives 50%. The bar is the range the result would probably fall in with other people like these, and the vertical line is the result for all clips.</p>
              <p>"Not the same" compares clips from two groups, for instance a calm and an angry one of the same person.</p>
              <p>People within a group have something in common, so telling them apart is often harder than among all. Groups with fewer than five people who have several clips are left out.</p>
            </HowToRead>
          </div>
          <GroupTable accuracy={accuracy} column={column} />
        </div>
      )}
      <p className="text-xs text-muted-foreground">
        {accuracy.files.toLocaleString("en")} clips of {accuracy.speakers} people, everyone counting the same.
        {failed > 0 && ` ${failed.toLocaleString("en")} more ${failed === 1 ? "clip was" : "clips were"} left out, mostly for having less than half a second of speech.`}
      </p>
    </>
  );
};

/** How far the voices of a dataset can be told apart, and for whom that works less well. */
export const VoiceAccuracyCard = ({ model, dataset, rows }: { model: string; dataset: string; rows: DatasetRow[] }) => {
  const [size, setSize] = useState(SIZES[0]);
  const [measured, setMeasured] = useState<Measured | null>(() => results.get(dataset) ?? null);
  const { progress, error, run, stop } = useVoiceJob(model, dataset);
  useEffect(() => setMeasured(results.get(dataset) ?? null), [dataset]);
  const isPossible = namesSpeakers(rows);

  const measure = () => {
    const files = filesOf(variedSample(rows, size));
    void run(files, async (signal, failed) => {
      const answer = { accuracy: await postJson("/voices/accuracy", { dataset, files }, signal), failed };
      results.set(dataset, answer);
      setMeasured(answer);
    });
  };

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">How well this works</CardTitle>
        <p className="text-xs text-muted-foreground">How often people are recognised and told apart in {datasetLabel(dataset)}, and whether that depends on who they are.</p>
      </CardHeader>
      <CardContent className="space-y-4 text-xs">
        {rows.length > 0 && !isPossible ? (
          <p className="py-4 text-center text-xs text-muted-foreground">This needs a dataset with a <code>speaker</code> column that names at least three people with several clips each.</p>
        ) : (
          <div className="flex flex-wrap items-center gap-2">
            <SizeSelect sizes={SIZES} size={size} onSize={setSize} available={rows.length} label="How many clips to measure with" disabled={progress !== null} />
            <Button size="sm" className="h-7 text-xs" variant={measured ? "outline" : "default"} disabled={rows.length === 0 || progress !== null} onClick={measure}>
              {measured ? "Measure again" : "Measure"}
            </Button>
            {measured && (
              <>
                <AskButton title="How well voices are told apart" className="ml-auto" attachment={() => chartAttachment(
                  `How well voices are recognised in ${datasetLabel(dataset)}`, accuracyTable(measured.accuracy), `All rates are shares from 0 to 1, each with its range. ${describeAccuracy(measured.accuracy)}`)} />
                <Button size="sm" variant="outline" className="h-7 text-xs" onClick={() => exportAccuracy(measured.accuracy)}>
                  <Download className="mr-1 h-3 w-3" />CSV
                </Button>
              </>
            )}
          </div>
        )}
        {progress && <JobStatus label="Listening to the voices" done={progress.done} total={progress.total} onCancel={stop} />}
        {error && <p className="text-xs text-destructive" role="alert">{error}</p>}
        {measured && <Details {...measured} />}
      </CardContent>
    </Card>
  );
};
