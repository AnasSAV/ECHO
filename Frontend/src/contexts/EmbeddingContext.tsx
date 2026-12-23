import React, { createContext, useContext, useState, useCallback, useRef } from 'react';
import { postJson, type Schema } from '@/lib/api';
import { runJob } from '@/lib/jobs';

export type EmbeddingPoint = Schema['EmbeddingPoint'];
type EmbeddingData = Schema['Embeddings'];

interface EmbeddingContextType {
  embeddingData: EmbeddingData | null;
  isLoading: boolean;
  /** Files done, while loading */
  progress: { done: number; total: number } | null;
  cancel: () => void;
  error: string | null;
  fetchEmbeddings: (
    model: string,
    dataset: string,
    files: string[],
    reductionMethod?: string,
    nComponents?: number
  ) => Promise<void>;
  clearEmbeddings: () => void;
}

const EmbeddingContext = createContext<EmbeddingContextType | undefined>(undefined);

export const useEmbedding = () => {
  const context = useContext(EmbeddingContext);
  if (context === undefined) {
    throw new Error('useEmbedding must be used within an EmbeddingProvider');
  }
  return context;
};

export const EmbeddingProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [embeddingData, setEmbeddingData] = useState<EmbeddingData | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  // Only the latest request may update the plot
  const requestRef = useRef<AbortController | null>(null);

  const fetchEmbeddings = useCallback(async (
    model: string,
    dataset: string,
    files: string[],
    reductionMethod: string = 'pca',
    nComponents: number = 3
  ) => {
    if (!files || files.length === 0) {
      setError('No files provided');
      return;
    }

    requestRef.current?.abort();
    const controller = new AbortController();
    requestRef.current = controller;
    const { signal } = controller;

    setIsLoading(true);
    setProgress({ done: 0, total: files.length });
    setError(null);

    try {
      await runJob({ kind: 'embeddings', model, dataset, files }, signal, status => setProgress({ done: status.done, total: status.total }));
      const data = await postJson('/inferences/embeddings', {
        model,
        dataset,
        files,
        reduction_method: reductionMethod,
        n_components: nComponents,
      }, signal);
      if (!signal.aborted) setEmbeddingData(data);
    } catch (err) {
      if (signal.aborted) return;
      setError(err instanceof Error ? err.message : 'Failed to fetch embeddings');
      console.error('Error fetching embeddings:', err);
    } finally {
      if (!signal.aborted) {
        setIsLoading(false);
        setProgress(null);
      }
    }
  }, []);

  const cancel = useCallback(() => {
    requestRef.current?.abort();
    setIsLoading(false);
    setProgress(null);
  }, []);

  const clearEmbeddings = useCallback(() => {
    cancel();
    setEmbeddingData(null);
    setError(null);
  }, [cancel]);

  return (
    <EmbeddingContext.Provider value={{
      embeddingData,
      isLoading,
      progress,
      cancel,
      error,
      fetchEmbeddings,
      clearEmbeddings,
    }}>
      {children}
    </EmbeddingContext.Provider>
  );
};
