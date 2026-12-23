import { getJson, type Schema } from "./api";

export type ModelTask = Schema["ModelInfo"]["task"];
/** What the interface needs to know of a model */
export type ModelInfo = Pick<Schema["ModelInfo"], "id" | "label" | "task">;

// Always there; the server may add more (EXTRA_MODELS)
let models: ModelInfo[] = [
  { id: "whisper-base", label: "Whisper Base", task: "transcription" },
  { id: "whisper-large", label: "Whisper Large v3", task: "transcription" },
  { id: "wavlm", label: "WavLM", task: "emotion" },
  { id: "wav2vec2", label: "Wav2Vec2", task: "emotion" },
];

/** Asks the server which models it has. Done once, before the first render. */
export async function loadModels(): Promise<void> {
  const listed = await getJson("/models");
  if (listed.length > 0) models = listed;
}

export const allModels = (): ModelInfo[] => models;

export const modelLabel = (id?: string | null): string => models.find(model => model.id === id)?.label ?? id ?? "";

export const isTranscription = (id?: string | null): boolean =>
  models.find(model => model.id === id)?.task === "transcription";

export const isEmotion = (id?: string | null): boolean => models.find(model => model.id === id)?.task === "emotion";
