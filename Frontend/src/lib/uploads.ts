import { toast } from "sonner";
import { uploadAudio } from "./api";
import { isAudioFile } from "./audioFiles";
import type { UploadedFile } from "@/types/api";

const MB = 1024 * 1024;

/**
 * Files in groups that can be sent in one request each. Cloudflare refuses requests over 100 MB, and
 * with small groups one can see how far it is. A file that is larger by itself is sent alone.
 */
export function inBatches<T extends { size: number }>(files: T[], maxBytes = 50 * MB, maxFiles = 50): T[][] {
  const batches: T[][] = [];
  let bytes = 0;
  for (const file of files) {
    const last = batches.at(-1);
    if (last && last.length < maxFiles && bytes + file.size <= maxBytes) {
      last.push(file);
      bytes += file.size;
    } else {
      batches.push([file]);
      bytes = file.size;
    }
  }
  return batches;
}

/** Uploads files one after another, telling how it goes. Used by every way to add files. */
export async function uploadFiles(files: File[], model: string, onUploaded?: (file: UploadedFile) => void): Promise<void> {
  for (const [i, file] of files.entries()) {
    if (!isAudioFile(file)) {
      toast.error(`Invalid file type: ${file.name}. Supported formats: WAV, MP3, M4A, FLAC`);
      continue;
    }
    const message = toast.loading(`Uploading and predicting ${file.name}${files.length > 1 ? ` (${i + 1} of ${files.length})` : ""}…`);
    try {
      const uploaded = await uploadAudio(file, model);
      toast.success(`Uploaded: ${file.name}`, { id: message });
      onUploaded?.(uploaded);
    } catch (error) {
      console.error("Upload error:", error);
      toast.error(`Failed to upload ${file.name}: ${error instanceof Error ? error.message : "Unknown error"}`, { id: message });
    }
  }
}
