import { useState } from "react";
import { Check, Download, Minus, TriangleAlert } from "lucide-react";
import { AskButton } from "@/components/assistant/AskButton";
import { HowToRead } from "@/components/common/HelpTip";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { resultAttachment } from "@/lib/assistant";
import { datasetLabel } from "@/lib/datasets";
import { columnLabel, defaultSplit, exportGroups, groupHeadline, hasClearDifference, measured, percent, type Evaluation, type GroupResult, type GroupedResults } from "@/lib/evaluation";
import { modelLabel } from "@/lib/models";

const VERDICTS = {
  worse: { text: "Worse than the others", icon: TriangleAlert, style: "text-red-700 font-medium" },
  better: { text: "Better than the others", icon: Check, style: "text-green-800 font-medium" },
  unclear: { text: "Not clearly different", icon: Minus, style: "text-muted-foreground" },
  too_few: { text: "Too few to tell", icon: Minus, style: "text-muted-foreground" },
} as const;

interface GroupTableProps {
  evaluation: Evaluation;
  split: GroupedResults;
  selected?: number | null;
  onSelect?: (group: number) => void;
  limit?: number;
}

/** A row per group with its rate, the range it may lie in, and how it compares with all others. */
export const GroupTable = ({ evaluation, split, selected, onSelect, limit = 12 }: GroupTableProps) => {
  const [showsAll, setShowsAll] = useState(false);
  const { task } = evaluation;
  const overall = task === "emotion" ? 1 - split.error_rate : split.error_rate;
  const rows = split.groups.map(group => ({ group, ...measured(task, group) }));
  const end = task === "emotion" ? 1 : Math.min(1, Math.max(overall * 1.5, ...rows.map(row => row.value * 1.25), 0.05));
  const x = (value: number) => `${(Math.min(value, end) / end) * 100}%`;
  const hasSpeakers = split.groups.some(group => group.speakers !== null);
  const shown = showsAll ? rows : rows.slice(0, limit);

  const describe = (group: GroupResult, low: number | null, high: number | null) =>
    low === null || high === null ? `${group.name}: a single ${hasSpeakers ? "speaker" : "file"}, so no range` : `${group.name}: probably between ${percent(low)} and ${percent(high)}`;

  return (
    <div className="space-y-2">
      <table className="w-full text-xs">
        <thead>
          <tr className="border-b border-border text-left text-muted-foreground">
            <th className="py-1 pr-3 font-medium">{columnLabel(split.column)}</th>
            <th className="pr-3 text-right font-medium">Files</th>
            {hasSpeakers && <th className="pr-3 text-right font-medium">Speakers</th>}
            <th className="pr-3 text-right font-medium">{task === "emotion" ? "Accuracy" : "WER"}</th>
            <th className="w-1/3 pr-3 font-medium">
              <span className="flex justify-between tabular-nums"><span>0%</span><span className="sr-only md:not-sr-only">Range</span><span>{percent(end, 0)}</span></span>
            </th>
            <th className="font-medium">Compared with the others</th>
          </tr>
        </thead>
        <tbody>
          {shown.map(({ group, value, low, high }, i) => {
            const { text, icon: Icon, style } = VERDICTS[group.verdict];
            return (
              <tr key={group.name} className={`border-b border-border ${selected === i ? "bg-blue-50" : ""}`}>
                <td className="py-1 pr-3">
                  {onSelect
                    ? <button className="text-left text-primary hover:underline" aria-pressed={selected === i} onClick={() => onSelect(i)}>{group.name}</button>
                    : group.name}
                </td>
                <td className="pr-3 text-right tabular-nums">{group.files.toLocaleString("en")}</td>
                {hasSpeakers && <td className="pr-3 text-right tabular-nums">{group.speakers ?? "–"}</td>}
                <td className="pr-3 text-right tabular-nums">{percent(value)}</td>
                <td className="pr-3">
                  <div className="relative h-4" role="img" aria-label={describe(group, low, high)} title={describe(group, low, high)}>
                    <div className="absolute inset-y-0 w-px bg-muted-foreground/60" style={{ left: x(overall) }} />
                    {low !== null && high !== null && (
                      <div className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded bg-primary/60" style={{ left: x(low), right: `calc(100% - ${x(high)})` }} />
                    )}
                    <div className="absolute top-1/2 h-2 w-2 -translate-x-1/2 -translate-y-1/2 rounded-full bg-primary ring-2 ring-card" style={{ left: x(value) }} />
                  </div>
                </td>
                <td className={`md:whitespace-nowrap ${style}`}><Icon className="mr-1 inline h-3 w-3" />{text}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {rows.length > shown.length && (
        <Button size="sm" variant="outline" className="h-6 text-xs print:hidden" onClick={() => setShowsAll(true)}>
          Show all {rows.length} groups
        </Button>
      )}
    </div>
  );
};

interface GroupResultsProps {
  evaluation: Evaluation;
  column: string | null;
  onColumn: (column: string) => void;
  selected: number | null;
  onSelect: (column: string, group: number) => void;
}

/** Whether the model does worse for some people or recordings, for one way of splitting the dataset. */
export const GroupResults = ({ evaluation, column, onColumn, selected, onSelect }: GroupResultsProps) => {
  const split = evaluation.grouped.find(s => s.column === column) ?? defaultSplit(evaluation.grouped);
  if (!split) return null;
  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center gap-2 text-xs">
        <span>Split by</span>
        <Select value={split.column} onValueChange={onColumn}>
          <SelectTrigger className="h-7 w-56 text-xs" aria-label="Split the results by"><SelectValue /></SelectTrigger>
          <SelectContent>
            {evaluation.grouped.map(option => (
              <SelectItem key={option.column} value={option.column}>
                {columnLabel(option.column)}{hasClearDifference(option) && <span className="ml-2 text-xs opacity-90">clear difference</span>}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
        <HowToRead chart="Results by group">
          <p>The dot is the group's result and the vertical line that of all files. The bar is the range the result would probably fall in for other people like these.</p>
          <p>Clips of one person are alike, so the range depends on how many <i>speakers</i> a group has and how much they differ, not only on its clips. Two speakers say little about an accent, however many clips there are.</p>
          <p>"Worse" and "better" mean that chance is an unlikely explanation. They don't tell the cause: a group may also have harder sentences or noisier recordings.</p>
          {evaluation.task === "transcription" && <p>Here a file has at most as many errors as words. Otherwise the few files where a model repeats itself endlessly would decide every comparison, so these rates can be lower than the overall word error rate.</p>}
          <p>Click a group to list its files.</p>
        </HowToRead>
        <AskButton title="Results by group" className="ml-auto" attachment={() => resultAttachment(
          `${modelLabel(evaluation.model)} on ${datasetLabel(evaluation.dataset)} by ${columnLabel(split.column).toLowerCase()}`, "group_results",
          { model: evaluation.model, dataset: evaluation.dataset, column: split.column })} />
        <Button size="sm" variant="outline" className="h-6 text-xs" onClick={() => exportGroups(evaluation)}>
          <Download className="mr-1 h-3 w-3" />CSV
        </Button>
      </div>
      <p className="text-xs" role="status">{groupHeadline(split)}</p>
      <div className="overflow-x-auto">
        <GroupTable key={`${evaluation.model} ${evaluation.dataset} ${split.column}`} evaluation={evaluation} split={split} selected={selected} onSelect={group => onSelect(split.column, group)} />
      </div>
    </div>
  );
};
