import { useCallback, useEffect, useRef, useState } from "react";
import { Loader2, Mic, Square } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle, DialogTrigger } from "@/components/ui/dialog";
import { uploadAudio } from "@/lib/api";
import { toWav } from "@/lib/wav";
import type { UploadedFile } from "@/types/api";

interface MicrophoneRecorderProps {
  model: string;
  onRecorded?: (file: UploadedFile) => void;
}

const MAX_SECONDS = 120;

function microphoneError(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError") return "The browser was not allowed to use the microphone. Allow it in the address bar and try again.";
    if (error.name === "NotFoundError") return "No microphone was found.";
  }
  return error instanceof Error ? error.message : "Unknown error";
}

/** Records from the microphone and uploads the recording like any other file. */
export const MicrophoneRecorder = ({ model, onRecorded }: MicrophoneRecorderProps) => {
  const [isOpen, setIsOpen] = useState(false);
  const [state, setState] = useState<"idle" | "recording" | "preparing" | "ready" | "uploading">("idle");
  const [seconds, setSeconds] = useState(0);
  const [recording, setRecording] = useState<{ wav: Blob; url: string } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const recorder = useRef<MediaRecorder | null>(null);
  // Raised when the dialog closes, so a recording that is still being prepared is dropped
  const session = useRef(0);
  const isSupported = !!navigator.mediaDevices?.getUserMedia && typeof MediaRecorder !== "undefined";

  const discard = useCallback(() => {
    session.current++;
    if (recorder.current?.state === "recording") recorder.current.stop();
    recorder.current = null;
    setRecording(before => {
      if (before) URL.revokeObjectURL(before.url);
      return null;
    });
    setState("idle");
    setSeconds(0);
    setError(null);
  }, []);
  // Also turns the microphone off when the page changes
  useEffect(() => discard, [discard]);

  useEffect(() => {
    if (state !== "recording") return;
    const started = Date.now();
    const timer = setInterval(() => {
      const passed = (Date.now() - started) / 1000;
      setSeconds(passed);
      if (passed >= MAX_SECONDS) recorder.current?.stop();
    }, 200);
    return () => clearInterval(timer);
  }, [state]);

  const start = async () => {
    discard();
    const current = session.current;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const stopStream = () => stream.getTracks().forEach(track => track.stop());
      if (session.current !== current) return stopStream();
      const chunks: Blob[] = [];
      const active = new MediaRecorder(stream);
      active.ondataavailable = event => chunks.push(event.data);
      active.onstop = async () => {
        stopStream();
        if (session.current !== current) return;
        setState("preparing");
        try {
          const { wav, duration } = await toWav(new Blob(chunks, { type: active.mimeType }));
          if (session.current !== current) return;
          setSeconds(duration);
          setRecording({ wav, url: URL.createObjectURL(wav) });
          setState("ready");
        } catch (err) {
          if (session.current !== current) return;
          setError(`The recording could not be read: ${microphoneError(err)}`);
          setState("idle");
        }
      };
      recorder.current = active;
      active.start();
      setState("recording");
    } catch (err) {
      if (session.current !== current) return;
      setError(microphoneError(err));
      setState("idle");
    }
  };

  const use = async () => {
    if (!recording) return;
    const current = session.current;
    setState("uploading");
    setError(null);
    try {
      const time = new Date().toTimeString().slice(0, 8).replace(/:/g, "-");
      const uploaded = await uploadAudio(new File([recording.wav], `recording_${time}.wav`, { type: "audio/wav" }), model);
      onRecorded?.(uploaded);
      if (session.current !== current) return;
      discard();
      setIsOpen(false);
    } catch (err) {
      if (session.current !== current) return;
      setError(err instanceof Error ? err.message : "Unknown error");
      setState("ready");
    }
  };

  return (
    <Dialog open={isOpen} onOpenChange={open => { setIsOpen(open); if (!open) discard(); }}>
      <DialogTrigger asChild>
        <Button size="sm" variant="secondary" className="h-7 text-xs"><Mic className="h-3 w-3 mr-1" />Record</Button>
      </DialogTrigger>
      <DialogContent className="max-w-md">
        <DialogHeader>
          <DialogTitle>Record with the microphone</DialogTitle>
          <DialogDescription>Up to {MAX_SECONDS / 60} minutes. The recording is added to your uploads.</DialogDescription>
        </DialogHeader>
        {!isSupported ? (
          <p className="text-sm text-muted-foreground">
            The microphone isn't available here. Browsers only allow it on https pages and on localhost.
          </p>
        ) : (
          <div className="space-y-4">
            <div className="flex items-center gap-3">
              {state === "recording"
                ? <Button variant="destructive" onClick={() => recorder.current?.stop()}><Square className="h-4 w-4 mr-2" />Stop</Button>
                : <Button variant={recording ? "outline" : "default"} onClick={start} disabled={state === "preparing" || state === "uploading"}><Mic className="h-4 w-4 mr-2" />{recording ? "Record again" : "Start"}</Button>}
              <span className="text-sm tabular-nums" role="timer">{seconds.toFixed(1)} s</span>
              {state === "recording" && <span className="text-xs text-red-700 flex items-center gap-1.5"><span className="w-2 h-2 rounded-full bg-red-600 animate-pulse" />Recording</span>}
              {state === "preparing" && <Loader2 className="h-4 w-4 animate-spin" />}
            </div>
            {recording && (
              <>
                <audio controls src={recording.url} className="w-full" />
                <Button className="w-full" onClick={use} disabled={state === "uploading"}>
                  {state === "uploading" ? <><Loader2 className="h-4 w-4 mr-2 animate-spin" />Uploading and predicting…</> : "Use this recording"}
                </Button>
              </>
            )}
          </div>
        )}
        {error && <p className="text-sm text-destructive">{error}</p>}
      </DialogContent>
    </Dialog>
  );
};
