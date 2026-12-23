import { useEffect, useState } from "react";
import { FileAudio } from "lucide-react";
import { Card, CardContent } from "@/components/ui/card";
import { uploadFiles } from "@/lib/uploads";
import type { UploadedFile } from "@/types/api";

interface AudioUploaderProps {
  onUploadSuccess?: (uploadResponse: UploadedFile) => void;
  model?: string;
}

const hasFiles = (event: DragEvent) => !!event.dataTransfer?.types.includes("Files");

/** Lets files be dropped anywhere in the window. Visible only while files are dragged over it. */
export const AudioUploader = ({ onUploadSuccess, model = "whisper-base" }: AudioUploaderProps) => {
  const [isDragging, setIsDragging] = useState(false);

  useEffect(() => {
    // Without this, the browser would open a dropped file instead of the app
    const onDragOver = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setIsDragging(true);
    };
    const onDragLeave = (event: DragEvent) => {
      if (event.relatedTarget === null) setIsDragging(false); // Left the window
    };
    const onDrop = (event: DragEvent) => {
      if (!hasFiles(event)) return;
      event.preventDefault();
      setIsDragging(false);
      uploadFiles(Array.from(event.dataTransfer!.files), model, onUploadSuccess);
    };
    window.addEventListener("dragover", onDragOver);
    window.addEventListener("dragleave", onDragLeave);
    window.addEventListener("drop", onDrop);
    return () => {
      window.removeEventListener("dragover", onDragOver);
      window.removeEventListener("dragleave", onDragLeave);
      window.removeEventListener("drop", onDrop);
    };
  }, [model, onUploadSuccess]);

  if (!isDragging) return null;
  return (
    <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-background/80 backdrop-blur-sm">
      <Card className="w-96 max-w-[90vw] border-2 border-dashed border-primary">
        <CardContent className="flex flex-col items-center gap-3 p-8 text-center">
          <FileAudio className="h-8 w-8 text-primary" />
          <div className="text-base font-medium">Drop files here</div>
          <div className="text-xs text-muted-foreground">Supports WAV, MP3, M4A, FLAC</div>
        </CardContent>
      </Card>
    </div>
  );
};
