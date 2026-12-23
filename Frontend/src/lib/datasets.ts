/** Datasets that come with the application; `custom:<name>` ones belong to the session. */
export const BUILT_IN_DATASETS = [
  { id: "common-voice", label: "Common Voice", about: "read sentences, for speech recognition" },
  { id: "ravdess", label: "RAVDESS", about: "acted emotions; the emotion model was trained on it" },
  { id: "crema-d", label: "CREMA-D", about: "acted emotions the emotion model has never seen" },
] as const;

export const datasetLabel = (id: string): string =>
  BUILT_IN_DATASETS.find(dataset => dataset.id === id)?.label ?? id.replace(/^custom:/, "");
