import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Slider } from "@/components/ui/slider";
import { Pause, Play, RotateCcw, RotateCw, Volume2 } from "lucide-react";

interface AudioPlayerProps {
  isPlaying: boolean;
  onPlayPause: () => void;
  currentTime?: number;
  duration?: number;
  onSeek?: (time: number) => void;
  onVolumeChange?: (volume: number) => void;
}

const SKIP = 2;

const formatTime = (seconds: number) => `${Math.floor(seconds / 60)}:${Math.floor(seconds % 60).toString().padStart(2, "0")}`;

export const AudioPlayer = ({ isPlaying, onPlayPause, currentTime = 0, duration = 0, onSeek, onVolumeChange }: AudioPlayerProps) => {
  const [volume, setVolume] = useState(100);
  const isEmpty = !(duration > 0);
  const skip = (seconds: number) => onSeek?.(Math.max(0, Math.min(duration, currentTime + seconds)));

  return (
    <div className="space-y-3">
      <div className="space-y-1">
        <div className="flex justify-between text-xs text-muted-foreground tabular-nums">
          <span>{formatTime(currentTime)}</span>
          <span>{formatTime(duration)}</span>
        </div>
        <Slider
          aria-label="Position in the clip"
          aria-valuetext={`${currentTime.toFixed(1)} of ${duration.toFixed(1)} seconds`}
          value={[currentTime]}
          onValueChange={([time]) => onSeek?.(time)}
          max={duration || 100}
          step={0.1}
          disabled={isEmpty}
        />
      </div>

      <div className="flex items-center justify-between">
        <div className="flex items-center gap-1">
          <Button size="icon" variant="ghost" aria-label={`Back ${SKIP} seconds`} title={`Back ${SKIP} s`} disabled={isEmpty} onClick={() => skip(-SKIP)}>
            <RotateCcw />
          </Button>
          <Button size="icon" aria-label={isPlaying ? "Pause" : "Play"} title={isPlaying ? "Pause" : "Play"} disabled={isEmpty} onClick={onPlayPause}>
            {isPlaying ? <Pause /> : <Play />}
          </Button>
          <Button size="icon" variant="ghost" aria-label={`Forward ${SKIP} seconds`} title={`Forward ${SKIP} s`} disabled={isEmpty} onClick={() => skip(SKIP)}>
            <RotateCw />
          </Button>
        </div>

        <div className="flex items-center gap-2">
          <Volume2 className="h-4 w-4 text-muted-foreground" aria-hidden />
          <Slider
            aria-label="Volume" aria-valuetext={`${volume}%`}
            value={[volume]}
            onValueChange={([value]) => { setVolume(value); onVolumeChange?.(value / 100); }}
            max={100}
            step={1}
            className="w-20"
          />
        </div>
      </div>
    </div>
  );
};
