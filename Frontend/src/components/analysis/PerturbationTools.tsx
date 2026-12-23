"use client"

import React, { useState, useEffect, useRef } from "react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Button } from "@/components/ui/button"
import { Slider } from "@/components/ui/slider"
import { Badge } from "@/components/ui/badge"
import { Checkbox } from "@/components/ui/checkbox"
import { RangeSlider } from "@/components/ui/range-slider"
import { AudioLines, Volume2, Scissors, Plus, Play, Zap, CheckCircle, XCircle } from "lucide-react"
import { JobStatus } from "@/components/common/JobStatus"
import { HelpTip } from "@/components/common/HelpTip"
import { WaveformViewer } from "../audio/WaveformViewer"
import { postJson } from "@/lib/api"
import { isTranscription } from "@/lib/models"
import { audioReference, audioUrl, predictionToText, uploadUrl } from "@/lib/audioFiles"
import type { PerturbationResult, UploadedFile } from "@/types/api"

const FREQUENCY_PRESETS: { label: string; range: [number, number] }[] = [
  { label: "Pitch of the voice", range: [0, 300] },
  { label: "Vowels", range: [300, 3000] },
  { label: "Consonants such as s and f", range: [3000, 8000] },
]

interface PerturbationToolsProps {
  selectedFile: UploadedFile | null;
  onPerturbationComplete?: (result: PerturbationResult) => void;
  onPredictionRefresh?: (file: UploadedFile, prediction: string) => void;
  model?: string;
  dataset?: string;
}

export const PerturbationTools: React.FC<PerturbationToolsProps> = ({
  selectedFile,
  onPerturbationComplete,
  onPredictionRefresh,
  model,
  dataset,
}) => {
  // Perturbation parameters
  const [noiseSnr, setNoiseSnr] = useState([20]) // dB between the clip and the noise
  const [maskRange, setMaskRange] = useState<[number, number]>([20, 40])
  const [frequencyRange, setFrequencyRange] = useState<[number, number]>([1000, 2000]) // Hz
  const [pitchShift, setPitchShift] = useState([2])
  const [timeStretch, setTimeStretch] = useState([110]) // 110% = 1.1x

  // Perturbation selection
  const [selectedPerturbations, setSelectedPerturbations] = useState({
    noise: false,
    timeMasking: false,
    frequencyMasking: false,
    pitchShift: false,
    timeStretch: false,
  })

  // State management
  const [isLoading, setIsLoading] = useState(false)
  const [perturbationResult, setPerturbationResult] = useState<PerturbationResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const request = useRef<AbortController | null>(null)

  // Clear perturbation results when selected file changes
  useEffect(() => {
    setPerturbationResult(null);
    setError(null);
    // A copy that is still being made belongs to the file before
    return () => {
      request.current?.abort();
      setIsLoading(false);
    };
  }, [selectedFile]);

  const cancel = () => {
    request.current?.abort();
    setIsLoading(false);
  };

  const handlePerturbationToggle = (perturbationType: keyof typeof selectedPerturbations) => {
    setSelectedPerturbations(prev => {
      const newState = {
        ...prev,
        [perturbationType]: !prev[perturbationType]
      };
      return newState;
    });
  }

  const handleAddPerturbations = async () => {
    if (!selectedFile) {
      setError("No file selected");
      return;
    }

    if (!Object.values(selectedPerturbations).some(Boolean)) {
      setError("Please select at least one perturbation type");
      return;
    }

    const { signal } = (request.current = new AbortController());
    setIsLoading(true);
    setError(null);

    try {
      const perturbations: { type: string; params: Record<string, number> }[] = [];

      if (selectedPerturbations.noise) {
        perturbations.push({
          type: "noise",
          params: {
            snr_db: noiseSnr[0]
          }
        });
      }

      if (selectedPerturbations.timeMasking) {
        perturbations.push({
          type: "time_masking",
          params: {
            mask_start_percent: maskRange[0],
            mask_end_percent: maskRange[1]
          }
        });
      }

      if (selectedPerturbations.frequencyMasking) {
        perturbations.push({
          type: "frequency_masking",
          params: {
            mask_freq_start: frequencyRange[0],
            mask_freq_end: frequencyRange[1]
          }
        });
      }

      if (selectedPerturbations.pitchShift) {
        perturbations.push({
          type: "pitch_shift",
          params: {
            pitch_shift_semitones: pitchShift[0]
          }
        });
      }

      if (selectedPerturbations.timeStretch) {
        perturbations.push({
          type: "time_stretch",
          params: {
            stretch_factor: timeStretch[0] / 100.0 // Convert percentage to decimal
          }
        });
      }

      const reference = audioReference(selectedFile, dataset);
      if (!reference) throw new Error("Select a file from a dataset or upload one");

      const result = await postJson<PerturbationResult>("/perturb", {
        perturbations,
        ...("file_path" in reference
          ? reference
          : { file_path: reference.dataset_file, dataset: reference.dataset }),
      }, signal);
      if (signal.aborted) return;
      setPerturbationResult(result);
      onPerturbationComplete?.(result);

      // Show the model's prediction for the perturbed copy as well
      if (result.success && model && onPredictionRefresh) {
        const perturbedFile: UploadedFile = {
          file_id: result.filename,
          filename: result.filename,
          file_path: result.perturbed_file,
          message: "Perturbed file",
          duration: result.duration_ms / 1000,
          sample_rate: result.sample_rate,
        };
        try {
          const prediction = await postJson("/inferences/run", { model, file_path: result.perturbed_file }, signal);
          onPredictionRefresh(perturbedFile, predictionToText(prediction));
        } catch (err) {
          if (signal.aborted) return;
          console.error("Prediction for the perturbed file failed:", err);
        }
      }
    } catch (err) {
      if (signal.aborted) return;
      const errorMessage = err instanceof Error ? err.message : "Unknown error occurred";
      setError(errorMessage);
      console.error("Error adding perturbations:", err);
    } finally {
      if (!signal.aborted) setIsLoading(false);
    }
  };


  return (
    <div className="space-y-4">
      {/* Error Display */}
      {error && (
        <Card className="border-destructive/20 bg-destructive/5">
          <CardContent className="pt-4">
            <div role="alert" className="flex items-center gap-2 text-destructive text-xs">
              <XCircle className="h-4 w-4" />
              {error}
            </div>
          </CardContent>
        </Card>
      )}

      {/* Perturbation Configuration */}
      <Card>
        <CardHeader className="pb-2">
          <div className="flex items-center gap-1.5">
            <CardTitle className="text-sm">Perturbation Configuration</CardTitle>
            <HelpTip about="perturbations">
              <p>Changes the clip on purpose to see whether the prediction survives. The original stays as it is.</p>
              <p>If a small change flips the prediction, the model was not sure of it, or relied on something fragile. The result appears under Selected Clip, next to the original.</p>
            </HelpTip>
          </div>
        </CardHeader>
        <CardContent className="space-y-4">
          {/* Noise Perturbation */}
          <div className="space-y-3 p-3 border rounded-lg">
            <div className="flex items-center space-x-2">
              <Checkbox
                id="noise-checkbox"
                checked={selectedPerturbations.noise}
                onCheckedChange={() => handlePerturbationToggle('noise')}

              />
              <Volume2 className="h-4 w-4 text-blue-600" />
              <label htmlFor="noise-checkbox" className="text-sm font-medium">
                Add Gaussian Noise
              </label>
            </div>

            {selectedPerturbations.noise && (
              <div className="space-y-2 pl-6">
                <div className="flex items-center justify-between">
                  <span className="text-xs">Signal-to-noise ratio</span>
                  <Badge variant="outline" className="text-xs border-blue-300 text-blue-700">{noiseSnr[0]} dB</Badge>
                </div>
                <Slider
                  aria-label="Signal-to-noise ratio"
                  aria-valuetext={`${noiseSnr[0]} dB`}
                  value={noiseSnr}
                  onValueChange={setNoiseSnr}
                  max={40}
                  step={1}
                  className="w-full"
                />
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>0 dB (as loud as the clip)</span>
                  <span>40 dB (barely audible)</span>
                </div>
              </div>
            )}
          </div>

          {/* Time Masking Perturbation */}
          <div className="space-y-3 p-3 border rounded-lg">
            <div className="flex items-center space-x-2">
              <Checkbox
                id="masking-checkbox"
                checked={selectedPerturbations.timeMasking}
                onCheckedChange={() => handlePerturbationToggle('timeMasking')}

              />
              <Scissors className="h-4 w-4 text-blue-600" />
              <label htmlFor="masking-checkbox" className="text-sm font-medium">
                Apply Time Masking
              </label>
            </div>

            {selectedPerturbations.timeMasking && (
              <div className="space-y-3 pl-6">
                <div className="flex items-center justify-between">
                  <span className="text-xs">Mask Region</span>
                  <Badge variant="outline" className="text-xs border-blue-300 text-blue-700">
                    {maskRange[0]}% - {maskRange[1]}%
                  </Badge>
                </div>

                {/* Visual representation of time mask */}
                <div className="relative h-8 bg-gray-100 rounded border">
                  <div
                    className="absolute top-0 h-full bg-blue-200 rounded transition-all duration-300 border border-blue-400"
                    style={{
                      left: `${maskRange[0]}%`,
                      width: `${maskRange[1] - maskRange[0]}%`
                    }}
                  >
                    <div className="absolute inset-0 flex items-center justify-center">
                      <span className="text-xs font-medium text-blue-800">
                        Masked
                      </span>
                    </div>
                  </div>
                  <div className="absolute inset-0 flex items-center justify-center text-xs text-muted-foreground">
                    Audio Timeline
                  </div>
                </div>

                {/* Dual-pointer range slider */}
                <div className="space-y-2">
                  <RangeSlider
                    aria-label="Masked part of the clip"
                    value={maskRange}
                    onValueChange={setMaskRange}
                    min={0}
                    max={100}
                    step={1}
                    className="w-full"
                    formatLabel={(value) => `${value}%`}
                  />
                </div>

                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>0% (Start)</span>
                  <span>50% (Middle)</span>
                  <span>100% (End)</span>
                </div>
              </div>
            )}
          </div>

          {/* Frequency Masking Perturbation */}
          <div className="space-y-3 p-3 border rounded-lg">
            <div className="flex items-center space-x-2">
              <Checkbox
                id="frequency-checkbox"
                checked={selectedPerturbations.frequencyMasking}
                onCheckedChange={() => handlePerturbationToggle('frequencyMasking')}

              />
              <AudioLines className="h-4 w-4 text-blue-600" />
              <label htmlFor="frequency-checkbox" className="text-sm font-medium">
                Apply Frequency Masking
              </label>
            </div>

            {selectedPerturbations.frequencyMasking && (
              <div className="space-y-3 pl-6">
                <div className="flex items-center justify-between">
                  <span className="text-xs">Frequencies to remove</span>
                  <Badge variant="outline" className="text-xs border-blue-300 text-blue-700">
                    {frequencyRange[0]} - {frequencyRange[1]} Hz
                  </Badge>
                </div>
                <RangeSlider
                  aria-label="Frequencies to remove"
                  value={frequencyRange}
                  onValueChange={setFrequencyRange}
                  min={0}
                  max={8000}
                  step={100}
                  minStepsBetweenThumbs={1}
                  className="w-full"
                  formatLabel={(value) => `${value} Hz`}
                />
                <div className="flex flex-wrap items-center gap-1.5 text-xs text-muted-foreground">
                  <span>For example</span>
                  {FREQUENCY_PRESETS.map(({ label, range }) => (
                    <Button key={label} type="button" size="sm" variant="outline" className="h-6 px-2 text-xs" onClick={() => setFrequencyRange(range)}>
                      {label}
                    </Button>
                  ))}
                </div>
              </div>
            )}
          </div>

          {/* Pitch Shift Perturbation */}
          <div className="space-y-3 p-3 border rounded-lg">
            <div className="flex items-center space-x-2">
              <Checkbox
                id="pitch-checkbox"
                checked={selectedPerturbations.pitchShift}
                onCheckedChange={() => handlePerturbationToggle('pitchShift')}

              />
              <Plus className="h-4 w-4 text-blue-600" />
              <label htmlFor="pitch-checkbox" className="text-sm font-medium">
                Apply Pitch Shift
              </label>
            </div>

            {selectedPerturbations.pitchShift && (
              <div className="space-y-2 pl-6">
                <div className="flex items-center justify-between">
                  <span className="text-xs">Pitch Shift</span>
                  <Badge variant="outline" className="text-xs border-blue-300 text-blue-700">
                    {pitchShift[0] > 0 ? "+" : ""}{pitchShift[0]} semitones
                  </Badge>
                </div>
                <Slider
                  aria-label="Pitch shift"
                  aria-valuetext={`${pitchShift[0]} semitones`}
                  value={pitchShift}
                  onValueChange={setPitchShift}
                  min={-6}
                  max={6}
                  step={1}
                  className="w-full"
                />
                <div className="flex justify-between text-xs text-muted-foreground">
                  <span>-6</span>
                  <span>0</span>
                  <span>+6</span>
                </div>
              </div>
            )}
          </div>

          {/* Time Stretch Perturbation - Hidden for Whisper models */}
          {!isTranscription(model) && (
            <div className="space-y-3 p-3 border rounded-lg">
              <div className="flex items-center space-x-2">
                <Checkbox
                  id="time-checkbox"
                  checked={selectedPerturbations.timeStretch}
                  onCheckedChange={() => handlePerturbationToggle('timeStretch')}

                />
                <Play className="h-4 w-4 text-blue-600" />
                <label htmlFor="time-checkbox" className="text-sm font-medium">
                  Apply Time Stretch
                </label>
              </div>

              {selectedPerturbations.timeStretch && (
                <div className="space-y-2 pl-6">
                  <div className="flex items-center justify-between">
                    <span className="text-xs">Time Stretch</span>
                    <Badge variant="outline" className="text-xs border-blue-300 text-blue-700">
                      {timeStretch[0]}% {timeStretch[0] < 100 ? "(Faster)" : timeStretch[0] > 100 ? "(Slower)" : "(Normal)"}
                    </Badge>
                  </div>
                  <Slider
                    aria-label="Time stretch"
                    aria-valuetext={`${timeStretch[0]}%`}
                    value={timeStretch}
                    onValueChange={setTimeStretch}
                    min={50}
                    max={200}
                    step={5}
                    className="w-full"
                  />
                  <div className="flex justify-between text-xs text-muted-foreground">
                    <span>50% (2x faster)</span>
                    <span>100%</span>
                    <span>200% (2x slower)</span>
                  </div>
                </div>
              )}
            </div>
          )}
        </CardContent>
      </Card>

      {/* Apply Perturbations Button */}
      <Card>
        <CardContent className="pt-4">
          <Button
            onClick={handleAddPerturbations}
            disabled={isLoading || !selectedFile || !Object.values(selectedPerturbations).some(Boolean)}
            className="w-full"
            size="lg"
          >
            <Zap className="h-4 w-4 mr-2" />
            Apply Perturbations
          </Button>
          {isLoading && <JobStatus className="mt-2" label="Changing the clip and predicting it again" onCancel={cancel} />}
          <p className="text-xs text-muted-foreground mt-2 text-center">
            {!selectedFile
              ? "Select a file to apply perturbations"
              : !Object.values(selectedPerturbations).some(Boolean)
              ? "Select at least one perturbation type"
              : `Apply perturbations to ${selectedFile.filename}`
            }
          </p>
        </CardContent>
      </Card>

      {/* Waveform Visualization */}
      {(selectedFile || perturbationResult) && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm">Audio Waveforms</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3">
            {/* Original Audio Waveform */}
            {selectedFile && (
              <div className="space-y-2">
                <div className="text-xs font-medium flex items-center gap-2">
                  Original Audio
                  <Badge variant="outline" className="text-xs">unchanged</Badge>
                </div>
                <WaveformViewer
                  audioUrl={audioUrl(selectedFile, dataset)}
                />
              </div>
            )}

            {/* Perturbed Audio Waveform */}
            {perturbationResult && perturbationResult.success && (
              <div className="space-y-2">
                <div className="text-xs font-medium flex items-center gap-2">
                  Perturbed Audio
                  <Badge variant="secondary" className="text-xs">changed</Badge>
                </div>
                <WaveformViewer
                  audioUrl={uploadUrl(perturbationResult.filename)}
                />
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Results */}
      {perturbationResult && (
        <Card>
          <CardHeader className="pb-2">
            <CardTitle className="text-sm flex items-center gap-2">
              Perturbation Results
              {perturbationResult.success ? (
                <CheckCircle className="h-4 w-4 text-green-700" />
              ) : (
                <XCircle className="h-4 w-4 text-red-600" />
              )}
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="text-xs space-y-2">
              <div className="font-medium">Applied Perturbations:</div>
              {perturbationResult.applied_perturbations.map((perturbation, idx) => (
                <div key={idx} className="p-2 bg-muted/50 rounded space-y-1">
                  <div className="flex items-center justify-between">
                    <Badge
                      variant={perturbation.status === "applied" ? "default" : "destructive"}
                      className="text-xs"
                    >
                      {perturbation.type.replace(/_/g, " ")}
                    </Badge>
                    <span className={`text-xs ${
                      perturbation.status === "applied" ? "text-green-700" : "text-red-600"
                    }`}>
                      {perturbation.status}
                    </span>
                  </div>
                  {perturbation.status === "failed" && perturbation.error && (
                    <div className="text-xs text-red-600">
                      Error: {perturbation.error}
                    </div>
                  )}
                </div>
              ))}

              <div className="mt-3 p-2 bg-blue-50 rounded border border-blue-200">
                <div className="text-xs font-medium text-blue-800 mb-1">Generated File</div>
                <div className="text-xs text-blue-700">
                  {perturbationResult.filename}
                </div>
                <div className="text-xs text-blue-600">
                  Duration: {(perturbationResult.duration_ms / 1000).toFixed(2)}s
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      )}
    </div>
  )
}
