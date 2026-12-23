import { isEmotion } from "./models";

export interface SaliencySegment {
  start_time: number;
  end_time: number;
  /** Below 0: works against the output */
  saliency: number;
  /** 0 to 1, relative to the strongest segment */
  intensity: number;
  word?: string;
}

/** POST /saliency/generate */
export interface SaliencyData {
  model: string;
  method: string;
  segments: SaliencySegment[];
  total_duration: number;
  /** Less than total_duration when the clip is too long to explain whole */
  analysed_duration: number;
  /** What the scores explain, e.g. "the transcript" */
  target: string;
  words?: { text: string; timestamp: [number, number] }[] | null;
  emotion?: string;
  series?: number[];
}

export interface SaliencyMethod {
  id: string;
  name: string;
  description: string;
}

const PATH_METHODS: SaliencyMethod[] = [
  { id: "lime", name: "LIME", description: "LIME: silences random stretches of the audio and measures the effect. The most reliable here, and the slowest." },
  { id: "ig", name: "Integrated Gradients", description: "Integrated Gradients: adds up the model's gradients on the way from silence to the clip." },
  { id: "shap", name: "GradientSHAP", description: "GradientSHAP: approximate SHAP values, from gradients at random noisy points between silence and the clip." },
];

/** Methods the backend offers for each kind of model; the first is the default. */
export function saliencyMethods(model?: string): SaliencyMethod[] {
  return isEmotion(model)
    ? [{ id: "gradcam", name: "Grad-CAM", description: "Grad-CAM: activations of the middle encoder layer, weighted by their gradients. Fast and coarse." }, ...PATH_METHODS]
    : [{ id: "gradient", name: "Gradient", description: "Gradient: how sensitive the transcript is to each moment. Fast; doesn't tell support from opposition." }, ...PATH_METHODS];
}

/** The chosen method if the model has it, otherwise the model's default. */
export function methodFor(model: string | undefined, chosen: string | null): SaliencyMethod {
  const methods = saliencyMethods(model);
  return methods.find(method => method.id === chosen) ?? methods[0];
}
