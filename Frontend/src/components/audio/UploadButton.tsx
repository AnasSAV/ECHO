import { useRef } from "react";
import { Upload } from "lucide-react";
import { Button, type ButtonProps } from "@/components/ui/button";
import { uploadFiles } from "@/lib/uploads";
import type { UploadedFile } from "@/types/api";

interface UploadButtonProps {
  model: string;
  onUploaded?: (file: UploadedFile) => void;
  variant?: ButtonProps["variant"];
}

export const UploadButton = ({ model, onUploaded, variant = "secondary" }: UploadButtonProps) => {
  const inputRef = useRef<HTMLInputElement>(null);
  return (
    <>
      <Button size="sm" variant={variant} title="Upload audio files (.wav, .mp3, .m4a, .flac)" onClick={() => inputRef.current?.click()}>
        <Upload className="h-3 w-3" />Upload
      </Button>
      <input
        ref={inputRef} type="file" accept="audio/*,.flac,.wav,.mp3,.m4a" multiple hidden aria-label="Audio files to upload"
        onChange={async event => {
          const input = event.target;
          await uploadFiles(Array.from(input.files ?? []), model, onUploaded);
          // Lets the same file be chosen again
          input.value = "";
        }}
      />
    </>
  );
};
