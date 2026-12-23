import { useEffect, useRef, useState } from "react";
import { Card } from "@/components/ui/card";
import WaveSurfer from "wavesurfer.js";
import { useChartColors } from "@/lib/chartColors";

interface WaveformViewerProps {
  audioUrl?: string;
  isPlaying?: boolean;
  onReady?: (wavesurfer: WaveSurfer) => void;
  onProgress?: (currentTime: number, duration: number) => void;
  /** Playback started or stopped, also by itself at the end */
  onPlayingChange?: (isPlaying: boolean) => void;
}

export const WaveformViewer = ({ audioUrl, isPlaying, onReady, onProgress, onPlayingChange }: WaveformViewerProps) => {
  const colors = useChartColors();
  const waveColors = { waveColor: colors.series[0], progressColor: colors.emphasis, cursorColor: colors.series[7] };
  const waveColorsRef = useRef(waveColors);
  waveColorsRef.current = waveColors;
  const waveformRef = useRef<HTMLDivElement>(null);
  const wavesurferRef = useRef<WaveSurfer | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // Latest callbacks, so the WaveSurfer listeners (registered once) never call stale ones
  const onReadyRef = useRef(onReady);
  const onProgressRef = useRef(onProgress);
  const onPlayingChangeRef = useRef(onPlayingChange);
  useEffect(() => {
    onReadyRef.current = onReady;
    onProgressRef.current = onProgress;
    onPlayingChangeRef.current = onPlayingChange;
  }, [onReady, onProgress, onPlayingChange]);

  // Initialize WaveSurfer instance
  useEffect(() => {
    if (!waveformRef.current) return;

    const wavesurfer = WaveSurfer.create({
      container: waveformRef.current,
      ...waveColorsRef.current,
      height: 80,
      normalize: true,
      barWidth: 2,
      barRadius: 1,
      cursorWidth: 1,
      hideScrollbar: true,
      // Send the session cookie: uploads and custom datasets belong to the session
      fetchParams: { credentials: 'include' },
    });

    wavesurferRef.current = wavesurfer;

    wavesurfer.on('ready', () => {
      setIsLoading(false);
      setError(null);
      onReadyRef.current?.(wavesurfer);
    });

    wavesurfer.on('audioprocess', (currentTime) => {
      onProgressRef.current?.(currentTime, wavesurfer.getDuration());
    });

    // Also when the position is set from outside while paused
    wavesurfer.on('seeking', () => {
      onProgressRef.current?.(wavesurfer.getCurrentTime(), wavesurfer.getDuration() || 0);
    });

    wavesurfer.on('play', () => onPlayingChangeRef.current?.(true));
    wavesurfer.on('pause', () => onPlayingChangeRef.current?.(false));
    wavesurfer.on('finish', () => onPlayingChangeRef.current?.(false));

    wavesurfer.on('error', (err) => {
      console.error('WaveSurfer error:', err);
      setError(`Failed to load audio file: ${err.message || 'Unknown error'}`);
      setIsLoading(false);
    });

    wavesurfer.on('loading', (progress) => {
      if (progress < 100) {
        setIsLoading(true);
      }
    });

    return () => {
      wavesurfer.destroy();
      wavesurferRef.current = null;
    };
  }, []); // Only run once when component mounts

  useEffect(() => wavesurferRef.current?.setOptions(waveColorsRef.current), [colors]);

  const loadAudio = (url: string) => {
    const wavesurfer = wavesurferRef.current;
    if (!wavesurfer) return;
    setIsLoading(true);
    setError(null);
    wavesurfer.load(url).catch((err: unknown) => {
      // Aborted when a newer URL replaces this one before it finishes
      if (err instanceof DOMException && err.name === 'AbortError') return;
      console.error('WaveSurfer load error:', err);
      setError(`Cannot load audio file: ${err instanceof Error ? err.message : 'Unknown error'}`);
      setIsLoading(false);
    });
  };

  // Handle audio URL changes
  useEffect(() => {
    if (audioUrl) {
      loadAudio(audioUrl);
    } else if (wavesurferRef.current?.getDecodedData()) {
      wavesurferRef.current.empty(); // Nothing selected any more
    }
  }, [audioUrl]);

  // Handle play/pause state
  useEffect(() => {
    if (!wavesurferRef.current || wavesurferRef.current.isPlaying() === !!isPlaying) return;
    
    try {
      if (isPlaying) {
        wavesurferRef.current.play();
      } else {
        wavesurferRef.current.pause();
      }
    } catch (err) {
      console.error('Error controlling playback:', err);
    }
  }, [isPlaying]);

  const formatTime = (seconds: number) => {
    const mins = Math.floor(seconds / 60);
    const secs = Math.floor(seconds % 60);
    return `${mins}:${secs.toString().padStart(2, '0')}`;
  };

  return (
    <Card className="p-3 shadow-sm">
      <div 
        ref={waveformRef}
        className="h-20 bg-card rounded relative min-h-[80px] border border-gray-200"
      >
        {isLoading && (
          <div className="absolute inset-0 flex items-center justify-center z-10 bg-card/90">
            <div className="text-xs text-blue-600 flex items-center gap-2">
              <div className="w-4 h-4 border-2 border-primary border-t-transparent rounded-full animate-spin"></div>
              Loading waveform...
            </div>
          </div>
        )}
        {error && (
          <div className="absolute inset-0 flex items-center justify-center z-10 bg-card/90">
            <div className="text-xs text-red-600 text-center px-2">
              <div className="font-medium">Error loading audio</div>
              <div className="mt-1">{error}</div>
              {audioUrl && (
                <div className="mt-2">
                  <button 
                    onClick={() => loadAudio(audioUrl)}
                    className="px-2 py-1 bg-primary text-primary-foreground rounded text-xs hover:bg-primary-hover"
                  >
                    Retry
                  </button>
                </div>
              )}
              {audioUrl && (
                <div className="mt-2 text-xs text-blue-600 break-all">
                  URL: {audioUrl}
                </div>
              )}
            </div>
          </div>
        )}
        {!audioUrl && !isLoading && !error && (
          <div className="absolute inset-0 flex items-center justify-center z-10">
            <div className="text-xs text-gray-500 text-center">
              <div>No audio file selected</div>
              <div className="mt-1">Upload and select a file to view waveform</div>
            </div>
          </div>
        )}
      </div>
      
      {/* Time markers and controls */}
      <div className="flex justify-between text-xs text-gray-600 mt-2">
        <span>0:00</span>
        <span className="text-center flex-1 italic">
          {audioUrl ? 'Click waveform to seek' : 'Waveform will appear here'}
        </span>
        <span>{audioUrl && wavesurferRef.current ? formatTime(wavesurferRef.current.getDuration() || 0) : '0:00'}</span>
      </div>
    
    </Card>
  );
};