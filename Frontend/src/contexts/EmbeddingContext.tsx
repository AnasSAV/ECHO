import React, { createContext, useContext, useState, useCallback, useRef } from 'react';
import { postJson } from '@/lib/api';
import { inChunks } from '@/lib/jobs';

const CHUNK = 16;

export interface EmbeddingPoint {
  filename: string;
  coordinates: number[];
}

interface EmbeddingData {
  model: string;
  dataset: string;
  reduction_method: string;
  n_components: number;
  /** Differences explained by clip length were taken out before reducing */
  length_removed?: boolean;
  embeddings: Array<{
    filename: string;
    embedding_dim: number;
  }>;
  reduced_embeddings?: EmbeddingPoint[];
  total_files: number;
  original_dimension: number;
}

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
      // The server keeps the embedding of every file. Asking for a few at a time first shows how far
      // it is, and stops soon after cancelling; the last request then only has to place the points.
      try {
        await inChunks(files, CHUNK, signal,
          chunk => postJson('/inferences/embeddings', { model, dataset, files: chunk, reduction_method: null }, signal),
          done => setProgress({ done, total: files.length }));
      } catch (err) {
        if (signal.aborted) return;
        // The request for all files reports what is wrong, unless it was only about these few
        console.warn('Some embeddings failed:', err);
      }
      if (signal.aborted) return;
      const data = await postJson<EmbeddingData>('/inferences/embeddings', {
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
