import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { RefreshCw } from "lucide-react";
import { useState, useEffect, useRef, useMemo } from "react";
import { AskButton } from "@/components/assistant/AskButton";
import { HowToRead } from "@/components/common/HelpTip";
import { JobStatus } from "@/components/common/JobStatus";
import { useSaliency } from "@/hooks/useSaliency";
import { useSamples } from "@/hooks/useSamples";
import { useWidth } from "@/hooks/useWidth";
import { clipArguments, resultAttachment } from "@/lib/assistant";
import { audioReference, audioUrl as audioUrlFor, type AudioSelection } from "@/lib/audioFiles";
import { loudness } from "@/lib/audioSamples";
import { useChartColors } from "@/lib/chartColors";
import { modelLabel } from "@/lib/models";
import { methodFor, saliencyMethods } from "@/lib/saliency";
import { ExplanationCheck } from "../analysis/ExplanationCheck";

const WHOLE_TRANSCRIPT = "all";

interface SaliencyVisualizationProps {
  selectedFile?: AudioSelection;
  model?: string;
  dataset?: string;
  /** Position of the word to explain; null for the whole transcript */
  wordIndex?: number | null;
  onWordChange?: (index: number | null) => void;
  /** Id of the chosen method; null for the model's default */
  method: string | null;
  onMethodChange: (method: string) => void;
}

const StaticWaveform = ({ audioUrl, duration }: { audioUrl: string; duration: number }) => {
  const colors = useChartColors();
  const { samples, failed } = useSamples(audioUrl);
  const [frameRef, width] = useWidth(600);
  const bars = Math.floor(width / 3);
  const wave = useMemo(() => (samples ? loudness(samples, bars) : null), [samples, bars]);

  return (
    <div ref={frameRef} className="relative h-12 rounded border border-border bg-card">
      {wave ? (
        <svg viewBox={`0 0 ${width} 48`} preserveAspectRatio="none" className="h-full w-full" role="img" aria-label="Waveform of the clip">
          {wave.map((value, i) => <rect key={i} x={i * 3} y={24 - value * 20} width="2" height={Math.max(1, value * 40)} fill={colors.muted} />)}
        </svg>
      ) : (
        <div className="absolute inset-0 flex items-center justify-center text-xs text-muted-foreground">
          {failed ? "No waveform: the browser could not read the audio" : "Reading the audio…"}
        </div>
      )}
      <div className="absolute bottom-0 left-1 text-xs text-muted-foreground bg-card/80 px-1 rounded">
        {duration.toFixed(1)} s
      </div>
    </div>
  );
};

export const SaliencyVisualization = ({ selectedFile, model, dataset, wordIndex = null, onWordChange, method: chosenMethod, onMethodChange }: SaliencyVisualizationProps) => {
  const method = methodFor(model, chosenMethod);
  const selectedMethod = method.id;
  const { data: saliencyData, isLoading: loading, wasCancelled, error, cancel, recompute } = useSaliency(selectedFile, model, dataset, selectedMethod, wordIndex);
  const reference = audioReference(selectedFile, dataset);
  // Kept while another word is computed, so the list doesn't disappear
  const [words, setWords] = useState<string[]>([]);
  useEffect(() => setWords([]), [selectedFile, model, dataset]);
  useEffect(() => {
    if (saliencyData) setWords(saliencyData.words?.map(w => w.text) ?? []);
  }, [saliencyData]);
  const [viewMode, setViewMode] = useState<"segments" | "heatmap">("segments");
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const canvasWrapRef = useRef<HTMLDivElement | null>(null);
  const [smoothStrength, setSmoothStrength] = useState(0.5); // 0..1
  const [clipPercent, setClipPercent] = useState(95); // 80..99
  const [hover, setHover] = useState<{ x: number; t: number; v: number } | null>(null);
  
  const audioUrl = audioUrlFor(selectedFile, dataset);

  // Draw heatmap when series updates
  useEffect(() => {
    if (!saliencyData?.series || viewMode !== "heatmap") return;
    const series = saliencyData.series;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = window.devicePixelRatio || 1;
    const cssWidth = (canvas.parentElement as HTMLElement)?.clientWidth || 600;
    const cssHeight = 64; // px
    canvas.width = Math.max(1, Math.floor(cssWidth * dpr));
    canvas.height = Math.max(1, Math.floor(cssHeight * dpr));
    canvas.style.width = `${cssWidth}px`;
    canvas.style.height = `${cssHeight}px`;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.scale(dpr, dpr);
    // simple moving average smoothing (frontend-only)
    const N = series.length;
    const win = Math.max(1, Math.floor((N / 100) * (0.1 + 0.9 * smoothStrength)));
    const smooth: number[] = new Array(N).fill(0);
    if (win > 1) {
      let acc = 0;
      for (let i = 0; i < N; i++) {
        acc += series[i];
        if (i >= win) acc -= series[i - win];
        smooth[i] = acc / Math.min(win, i + 1);
      }
    } else {
      for (let i = 0; i < N; i++) smooth[i] = series[i];
    }
    // percentile clipping (frontend)
    const sorted = [...smooth].sort((a, b) => a - b);
    const p = Math.max(80, Math.min(99, clipPercent));
    const idx = Math.min(N - 1, Math.max(0, Math.floor((p / 100) * (N - 1))));
    const pVal = sorted[idx] || 1;
    for (let i = 0; i < N; i++) smooth[i] = Math.min(smooth[i], pVal);
    // renormalize to [0,1]
    const mn = Math.min(...smooth);
    const mx = Math.max(...smooth);
    const rng = Math.max(1e-9, mx - mn);
    for (let i = 0; i < N; i++) smooth[i] = (smooth[i] - mn) / rng;
    // draw columns
    const w = cssWidth / N;
    const h = cssHeight;
    for (let i = 0; i < N; i++) {
      const v = Math.max(0, Math.min(1, smooth[i]));
      ctx.fillStyle = intensityToColor(v);
      ctx.globalAlpha = 0.2 + 0.8 * v;
      ctx.fillRect(i * w, 0, Math.max(1, w), h);
    }
    ctx.globalAlpha = 1;
  }, [saliencyData?.series, viewMode, smoothStrength, clipPercent]);

  const intensityToColor = (v: number) => {
    // Interpolate between low (teal), medium (yellow), high (orange-red)
    const clamp = (x: number) => Math.max(0, Math.min(1, x));
    const mix = (a: number, b: number, t: number) => a + (b - a) * t;
    // HSL anchors (from index.css design system):
    // low: 178 68% 78%  | medium: 45 93% 58% | high: 15 86% 58%
    let h: number, s: number, l: number;
    if (v < 0.5) {
      const t = clamp(v / 0.5);
      h = mix(178, 45, t);
      s = mix(68, 93, t);
      l = mix(78, 58, t);
    } else {
      const t = clamp((v - 0.5) / 0.5);
      h = mix(45, 15, t);
      s = mix(93, 86, t);
      l = mix(58, 58, t);
    }
    return `hsl(${h} ${s}% ${l}%)`;
  };

  const generateSaliencyBars = () => {
    if (!saliencyData || !saliencyData.segments || saliencyData.segments.length === 0) return [];
    // Placed on the time axis of the waveform above, gaps between words included
    const total = Math.max(0.001, saliencyData.total_duration || 0);

    return saliencyData.segments.map((segment, i) => {
      const duration = Math.max(0, (segment.end_time - segment.start_time));
      const widthPct = Math.max(0.1, (duration / total) * 100); // ensure minimally visible
      const intensity = typeof segment.intensity === 'number' ? segment.intensity : 0;
      let colorClass = "saliency-low";
      if (intensity > 0.7) colorClass = "saliency-high";
      else if (intensity > 0.4) colorClass = "saliency-medium";

      return (
        <div
          key={i}
          role="img"
          aria-label={`${segment.word ?? "Segment"}: ${(intensity * 100).toFixed(0)}%`}
          className={`${colorClass} absolute h-full border-r border-background/20`}
          style={{
            left: `${(segment.start_time / total) * 100}%`,
            opacity: Math.max(0.15, Math.min(1, 0.3 + intensity * 0.7)),
            width: `${widthPct}%`,
            minWidth: 1
          }}
          title={`Time: ${segment.start_time.toFixed(1)}-${segment.end_time.toFixed(1)}s, ${segment.saliency < 0 ? 'works against the output' : `Intensity: ${(intensity * 100).toFixed(0)}%`}${segment.word ? `, Word: ${segment.word}` : ''}`}
        />
      );
    });
  };

  return (
    <div className="space-y-4">
      <Card>
        <CardHeader className="pb-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-3">
              <CardTitle className="text-sm">Saliency Overlay</CardTitle>
              <HowToRead chart="Saliency Overlay">
                <p>The strip under the waveform marks the parts of the clip that the output is based on. It uses the same time axis as the waveform.</p>
                <p><b>Segments</b> shows one box per word or stretch; point at a box for its exact value. <b>Heatmap</b> shows the same moment by moment.</p>
                <p>100% is the most important part of this clip, so values can't be compared between clips. The list below names the strongest parts.</p>
                <p>An explanation can be wrong. "Check" at the bottom tests whether the marked parts really matter.</p>
              </HowToRead>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {/* View toggle */}
              <div className="flex rounded border border-border overflow-hidden">
                <button
                  className={`px-2 h-6 text-xs ${viewMode === 'segments' ? 'bg-secondary' : 'bg-background'}`}
                  type="button"
                  aria-pressed={viewMode === 'segments'}
                  onClick={() => setViewMode('segments')}
                >Segments</button>
                <button
                  className={`px-2 h-6 text-xs ${viewMode === 'heatmap' ? 'bg-secondary' : 'bg-background'}`}
                  type="button"
                  aria-pressed={viewMode === 'heatmap'}
                  onClick={() => setViewMode('heatmap')}
                >Heatmap</button>
              </div>
              {viewMode === 'heatmap' && (
                <div className="flex items-center gap-2">
                  <label className="flex items-center gap-1 text-xs text-muted-foreground">
                    Smooth
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={smoothStrength}
                      onChange={(e) => setSmoothStrength(parseFloat(e.target.value))}
                    />
                  </label>
                  <label className="flex items-center gap-1 text-xs text-muted-foreground">
                    Clip {clipPercent}%
                    <input
                      type="range"
                      min={80}
                      max={99}
                      step={1}
                      value={clipPercent}
                      onChange={(e) => setClipPercent(parseInt(e.target.value))}
                    />
                  </label>
                </div>
              )}
              {words.length > 0 && (
                <Select value={wordIndex === null ? WHOLE_TRANSCRIPT : String(wordIndex)}
                  onValueChange={(value) => onWordChange?.(value === WHOLE_TRANSCRIPT ? null : Number(value))}>
                  <SelectTrigger className="w-36 h-6 text-xs" aria-label="What to explain">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value={WHOLE_TRANSCRIPT}>Whole transcript</SelectItem>
                    {words.map((text, i) => (
                      <SelectItem key={i} value={i.toString()}>{i + 1}. {text}</SelectItem>
                    ))}
                  </SelectContent>
                </Select>
              )}
              <Select value={selectedMethod} onValueChange={onMethodChange}>
                <SelectTrigger className="w-36 h-6 text-xs" aria-label="Saliency method">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  {saliencyMethods(model).map(m => (
                    <SelectItem key={m.id} value={m.id}>{m.name}</SelectItem>
                  ))}
                </SelectContent>
              </Select>
              {saliencyData && !loading && !error && model && dataset && (
                <AskButton title="Saliency: what the output is based on" attachment={() => {
                  const clip = clipArguments(selectedFile, dataset);
                  return clip && resultAttachment(`Saliency of ${modelLabel(model)} for ${clip.args.file}`, "clip_explanation",
                    { model, method: selectedMethod, ...(wordIndex == null ? {} : { word: wordIndex + 1 }), ...clip.args }, clip.uploads);
                }} />
              )}
              <Button size="sm" variant="outline" className="h-6" title="Compute again" aria-label="Compute again" disabled={loading}
                onClick={recompute}>
                <RefreshCw className="h-3 w-3" />
              </Button>
            </div>
          </div>
        </CardHeader>
        <CardContent className="space-y-3">
          {error && (
            <div role="alert" className="text-xs text-destructive bg-destructive/10 p-2 rounded">
              Error: {error}
            </div>
          )}
          
          {!reference && <p className="py-6 text-center text-xs text-muted-foreground mb-0">Select an audio file to see what its output is based on.</p>}
          {loading && <JobStatus key={`${selectedMethod} ${wordIndex}`} label={`Computing saliency with ${method.name}`} onCancel={cancel} />}
          {wasCancelled && !loading && (
            <p className="text-xs text-muted-foreground mb-0">
              Cancelled. <button type="button" className="text-primary underline" onClick={recompute}>Compute it after all</button>
            </p>
          )}
          
          {!loading && !error && saliencyData && (
            <>
              <div className="text-xs text-muted-foreground">
                Which parts of the audio led to {saliencyData.target}.
                {saliencyData.analysed_duration < saliencyData.total_duration - 0.05 && (
                  <> Only the first {saliencyData.analysed_duration.toFixed(0)} s of {saliencyData.total_duration.toFixed(0)} s are analysed.</>
                )}
              </div>

              {/* Static Waveform Display */}
              {audioUrl && (
                <div className="mb-3">
                  <div className="text-xs text-muted-foreground mb-2 font-medium">Audio Waveform</div>
                  <StaticWaveform 
                    audioUrl={audioUrl} 
                    duration={saliencyData.total_duration || 0} 
                  />
                </div>
              )}
              
              {/* Saliency overlay */}
              <div className="relative">
                <div className="h-16 bg-muted/30 rounded mb-2"></div>
                
                {/* Saliency overlay */}
                {viewMode === 'heatmap' && saliencyData.series && saliencyData.series.length > 0 ? (
                  <div ref={canvasWrapRef} className="absolute inset-y-0 left-0 z-10 rounded overflow-hidden"
                       style={{ width: `${(saliencyData.analysed_duration / Math.max(0.001, saliencyData.total_duration)) * 100}%` }}
                       onMouseMove={(e) => {
                         if (!canvasWrapRef.current || !saliencyData?.series) return;
                         const rect = canvasWrapRef.current.getBoundingClientRect();
                         const x = Math.max(0, Math.min(rect.width, e.clientX - rect.left));
                         const N = saliencyData.series.length;
                         const idx = Math.max(0, Math.min(N - 1, Math.floor((x / rect.width) * N)));
                         const t = saliencyData.analysed_duration * (idx / Math.max(1, N - 1));
                         const v = saliencyData.series[idx] || 0;
                         setHover({ x, t, v });
                       }}
                       onMouseLeave={() => setHover(null)}>
                    <canvas ref={canvasRef} className="w-full h-16" />
                    {hover && (
                      <div className="absolute -top-6" style={{ left: Math.max(0, Math.min(hover.x, (canvasWrapRef.current?.clientWidth||0)-40)) }}>
                        <div className="px-1 py-0.5 rounded bg-background/80 text-xs shadow border border-border">
                          {hover.t.toFixed(2)}s · {(hover.v * 100).toFixed(0)}%
                        </div>
                      </div>
                    )}
                  </div>
                ) : (
                  <div className="absolute inset-0 z-10 rounded overflow-hidden">
                    {saliencyData.segments && saliencyData.segments.length > 0 ? (
                      generateSaliencyBars()
                    ) : (
                      <div className="w-full h-full flex items-center justify-center text-xs text-muted-foreground">
                        No saliency segments returned
                      </div>
                    )}
                  </div>
                )}
                {/* How much detail there is */}
                <div className="absolute bottom-0 right-1 z-20 text-xs text-muted-foreground bg-background/60 rounded px-1">
                  {saliencyData.segments?.length || 0} segments · {saliencyData.total_duration?.toFixed?.(1) || 0}s{saliencyData.series?.length ? ` · ${saliencyData.series.length} points` : ''}
                </div>
              </div>
            </>
          )}

          {/* Legend + method helper */}
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <div className="flex items-center gap-1">
              <div className="w-3 h-3 saliency-low rounded"></div>
              <span>Low</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-3 h-3 saliency-medium rounded"></div>
              <span>Medium</span>
            </div>
            <div className="flex items-center gap-1">
              <div className="w-3 h-3 saliency-high rounded"></div>
              <span>High</span>
            </div>
            {viewMode === 'heatmap' && (
              <div className="flex items-center gap-2">
                <div className="w-40 h-2 rounded bg-gradient-to-r from-[hsl(var(--saliency-low))] via-[hsl(var(--saliency-medium))] to-[hsl(var(--saliency-high))]"></div>
                <span className="text-muted-foreground">Heatmap intensity</span>
              </div>
            )}
            <div className="text-muted-foreground">
              {method.description}
            </div>
          </div>

          {/* Time segments */}
          {!loading && !error && saliencyData && (
            <div className="text-xs space-y-2">
              <div className="font-medium">Top Salient Segments:</div>
              {saliencyData.segments
                .filter(segment => segment.intensity > 0)
                .sort((a, b) => b.intensity - a.intensity)
                .slice(0, 5)
                .map((segment, idx) => (
                  <div key={idx} className="flex items-center justify-between p-2 bg-muted/50 rounded">
                    <div className="flex items-center gap-2">
                      <Badge variant="outline" className="text-xs">
                        {segment.start_time.toFixed(1)}-{segment.end_time.toFixed(1)}s
                      </Badge>
                      <span className="font-mono">{segment.word || 'segment'}</span>
                    </div>
                    <span className="text-muted-foreground">{(segment.intensity * 100).toFixed(0)}%</span>
                  </div>
                ))}
            </div>
          )}

          {!loading && !error && saliencyData && model && reference && (
            <ExplanationCheck
              // The result belongs to one explanation
              key={JSON.stringify([reference, model, selectedMethod, wordIndex])}
              model={model} method={selectedMethod} wordIndex={wordIndex} reference={reference}
            />
          )}
        </CardContent>
      </Card>
    </div>
  );
};