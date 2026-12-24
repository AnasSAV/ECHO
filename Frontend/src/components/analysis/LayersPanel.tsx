import { useEffect, useMemo, useRef, useState } from "react";
import { Download } from "lucide-react";
import { LayerMap } from "@/components/charts/LayerMap";
import { LineChart, type Series } from "@/components/charts/LineChart";
import { JobStatus } from "@/components/common/JobStatus";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { postJson } from "@/lib/api";
import { useChartColors } from "@/lib/chartColors";
import { rowFilename, type DatasetRow } from "@/lib/datasetRows";
import { datasetLabel, variedSample } from "@/lib/datasets";
import { columnLabel, percent } from "@/lib/evaluation";
import { runJob } from "@/lib/jobs";
import { modelLabel } from "@/lib/models";
import { bestLayer, describeProperty, exportProbe, isKnown, type Probe, type ProbedProperty } from "@/lib/probe";

const SIZES = [300, 600, 1500];
const USUAL = 600;
/** Same as the server's */
const FEWEST = 50;

// Results outlive the panel, which is gone while another tab is open
const results = new Map<string, Probe>();

interface LayersPanelProps {
  model: string;
  dataset: string;
  rows: DatasetRow[];
}

const PropertyChart = ({ probe, property }: { probe: Probe; property: ProbedProperty }) => {
  const colors = useChartColors();
  const label = columnLabel(property.name);
  const flat = (value: number) => property.layers.map(() => Math.max(0, value));
  const shown = (value: number) => Math.max(0, Math.min(1, value));
  const series: Series[] = [
    {
      name: property.values ? "Right answers" : "Differences explained", color: colors.series[0],
      values: property.layers.map(({ score }) => shown(score)),
      range: [property.layers.map(({ low }) => shown(low)), property.layers.map(({ high }) => shown(high))],
    },
    ...(property.from_sound === null ? [] : [{ name: "From length, loudness and pitch alone", color: colors.series[1], values: flat(property.from_sound), dashed: true, unmarked: true }]),
    { name: "Chance, at most", color: colors.other, values: flat(property.chance), dashed: true, unmarked: true },
  ];
  const known = isKnown(property);
  return (
    <div className="space-y-2">
      <p className="text-xs" role="status">{describeProperty(property)}</p>
      <LineChart
        title={`${label} through the layers`}
        filename={`layers_${property.name}_${probe.model}_${probe.dataset}`}
        points={property.layers.map((_, i) => (i === 0 ? "in" : String(i)))}
        xLabel="Layer" yLabel={property.values ? "Right answers" : "Differences explained"} yMax={1}
        format={value => percent(value, 0)}
        series={series}
        reference={known ? { index: bestLayer(property), label: "the layer from which it can be read best" } : undefined}
        help={
          <>
            {property.values
              ? <p>The height is how often the classifier is right, averaged over the {property.values.length} possible answers so that rare ones count as much. Guessing gives {percent(property.guessing, 0)}.</p>
              : <p>The height is how much of the differences between clips the classifier can predict. 0% is as good as always saying the average.</p>}
            <p>The band is the range the result would probably fall in with other {property.speakers !== null && property.new_speakers ? "speakers" : "clips"} like these.</p>
            {property.from_sound !== null && <p>The second line shows how far one gets without the model, from the length, loudness and pitch of the clip. Only what lies above it is something the model worked out.</p>}
            <p>The lowest line is what the best layer reaches by luck: with shuffled labels it stays below that in 95% of cases.</p>
          </>
        }
      />
      <p className="text-xs text-muted-foreground">
        {property.files.toLocaleString("en")} clips{property.speakers !== null && ` of ${property.speakers} speakers`}
        {property.values && `, ${property.values.length} possible answers${property.values.length <= 12 ? `: ${property.values.join(", ")}` : ""}`}.{" "}
        {property.new_speakers ? "Tested on speakers that the classifier hadn't heard."
          : property.speakers !== null ? "To recognise a speaker, the classifier has heard other clips of them."
          : "The dataset doesn't say who speaks, so the classifier may have heard the same voices before, which makes the result too good."}
        {property.left_out.length > 0 && ` Left out, with too few clips or speakers: ${property.left_out.slice(0, 8).join(", ")}${property.left_out.length > 8 ? ` and ${property.left_out.length - 8} more` : ""}.`}
      </p>
    </div>
  );
};

/** What a model has learned: which properties of a clip can be read from each of its layers. */
export const LayersPanel = ({ model, dataset, rows }: LayersPanelProps) => {
  const [size, setSize] = useState(USUAL);
  const files = useMemo(() => variedSample(rows, size).map(rowFilename), [rows, size]);
  const key = `${model} ${dataset} ${size} ${rows.length}`;
  const [probe, setProbe] = useState<Probe | null>(() => results.get(key) ?? null);
  const [selected, setSelected] = useState(0);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);

  // The rows arrive after the panel, and the size can change
  useEffect(() => setProbe(results.get(key) ?? null), [key]);
  useEffect(() => () => controller.current?.abort(), []);

  const stop = () => {
    controller.current?.abort();
    setProgress(null);
  };
  const start = async () => {
    controller.current?.abort();
    const { signal } = (controller.current = new AbortController());
    setError(null);
    setProgress({ done: 0, total: files.length });
    try {
      await runJob({ kind: "layers", model, dataset, files }, signal, ({ done, total }) => setProgress({ done, total }));
      const result = await postJson("/probe", { model, dataset, files }, signal);
      results.set(key, result);
      setProbe(result);
      setSelected(0);
    } catch (err) {
      if (signal.aborted) return;
      setError(err instanceof Error ? err.message : "Unknown error");
    }
    if (!signal.aborted) setProgress(null);
  };

  const sizes = SIZES.filter((s, i) => i === 0 || SIZES[i - 1] < rows.length);
  const property = probe?.properties[selected];
  const isComputed = progress !== null && progress.done >= progress.total;

  return (
    <Card>
      <CardHeader className="pb-2">
        <CardTitle className="text-sm">What the model has learned</CardTitle>
        <p className="text-xs text-muted-foreground">Which properties of a clip, such as the emotion or who speaks, can be read from each layer of the model.</p>
      </CardHeader>
      <CardContent className="space-y-4">
        {rows.length > 0 && rows.length < FEWEST ? (
          <p className="py-8 text-center text-xs text-muted-foreground">At least {FEWEST} clips are needed for this, and the dataset has {rows.length}.</p>
        ) : (
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {sizes.length > 1 && (
              <Select value={String(size)} onValueChange={value => setSize(Number(value))} disabled={progress !== null}>
                <SelectTrigger className="h-7 w-44 text-xs" aria-label="How many clips to use"><SelectValue /></SelectTrigger>
                <SelectContent>
                  {sizes.map(s => <SelectItem key={s} value={String(s)}>{rows.length <= s ? `All ${rows.length.toLocaleString("en")} clips` : `${s.toLocaleString("en")} clips, varied`}</SelectItem>)}
                </SelectContent>
              </Select>
            )}
            <Button size="sm" variant={probe ? "outline" : "default"} className="h-7 text-xs" disabled={rows.length === 0 || progress !== null} onClick={start}>
              {probe ? "Run again" : "Run"}
            </Button>
            {probe && (
              <Button size="sm" variant="outline" className="ml-auto h-7 text-xs" onClick={() => exportProbe(probe)}>
                <Download className="mr-1 h-3 w-3" />CSV
              </Button>
            )}
          </div>
        )}

        {progress && !isComputed && <JobStatus key="layers" label="Collecting what every layer gives out" done={progress.done} total={progress.total} onCancel={stop} />}
        {isComputed && <JobStatus key="probe" label="Testing what can be read from the layers" onCancel={stop} />}
        {error && <p className="text-xs text-destructive" role="alert">{error}</p>}

        {probe && property && (
          <>
            <LayerMap probe={probe} selected={selected} onSelect={setSelected} filename={`layers_${model}_${dataset}`} />
            <PropertyChart probe={probe} property={property} />
          </>
        )}
        {!probe && !progress && !error && rows.length >= FEWEST && (
          <p className="py-6 text-center text-xs text-muted-foreground">
            Run it to see what {modelLabel(model)} knows about the clips of {datasetLabel(dataset)}, and in which layer.
          </p>
        )}
      </CardContent>
    </Card>
  );
};
