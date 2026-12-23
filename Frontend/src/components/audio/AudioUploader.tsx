import { useCallback } from "react";
import { useDropzone } from "react-dropzone";
import { Card, CardContent } from "@/components/ui/card";
import { Upload, FileAudio } from "lucide-react";
import { toast } from "sonner";
import { uploadAudio } from "@/lib/api";
import { AUDIO_EXTENSIONS, isAudioFile } from "@/lib/audioFiles";
import type { UploadedFile } from "@/types/api";

interface AudioUploaderProps {
  onUploadSuccess?: (uploadResponse: UploadedFile) => void;
  model?: string;
}

export const AudioUploader = ({ onUploadSuccess, model = "whisper-base" }: AudioUploaderProps) => {
  const onDrop = useCallback(async (acceptedFiles: File[]) => {
    for (const file of acceptedFiles) {
      if (!isAudioFile(file)) {
        toast.error(`Invalid file type: ${file.name}. Supported formats: WAV, MP3, M4A, FLAC`);
        continue;
      }
      try {
        const uploaded = await uploadAudio(file, model);
        toast.success(`Uploaded: ${file.name}`);
        onUploadSuccess?.(uploaded);
      } catch (error) {
        console.error('Upload error:', error);
        toast.error(`Failed to upload ${file.name}: ${error instanceof Error ? error.message : 'Unknown error'}`);
      }
    }
  }, [model, onUploadSuccess]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'audio/*': AUDIO_EXTENSIONS
    },
    multiple: true
  });

  return (
    <>
      {/* Upload drop zone overlay - only visible when dragging */}
      <div
        {...getRootProps()}
        className={`
          fixed inset-0 bg-background/80 backdrop-blur-sm z-50 flex items-center justify-center
          transition-opacity duration-200
          ${isDragActive ? 'opacity-100' : 'opacity-0 pointer-events-none'}
        `}
      >
        <input {...getInputProps()} />
        <Card className="w-96 border-2 border-dashed border-primary">
          <CardContent className="p-8 text-center">
            <div className="flex flex-col items-center gap-4">
              <div className="p-4 rounded-full bg-primary/10">
                <FileAudio className="h-8 w-8 text-primary" />
              </div>
              <div>
                <h3 className="font-medium">Drop files here</h3>
                <p className="text-sm text-muted-foreground mt-1">
                  Supports WAV, MP3, M4A, FLAC
                </p>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </>
  );
};
