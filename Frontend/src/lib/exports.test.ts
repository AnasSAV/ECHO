import { expect, it } from "vitest";
import { toCsv } from "./exports";
import { encodeWav } from "./wav";

it("quotes what needs it and never writes a formula", () => {
  expect(toCsv(["a", "b"], [['say "hi", you', -1], ["=1+1", null], [true, "two\nlines"]]))
    .toBe('a,b\r\n"say ""hi"", you",-1\r\n\'=1+1,\r\ntrue,"two\nlines"\r\n');
});

it("writes a 16-bit mono WAV", async () => {
  const wav = encodeWav(new Float32Array([0, 1, -1, 5]), 16000);
  const buffer = await new Promise<ArrayBuffer>(resolve => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as ArrayBuffer);
    reader.readAsArrayBuffer(wav);
  });
  const view = new DataView(buffer);
  expect(view.byteLength).toBe(52);
  expect(view.getUint32(24, true)).toBe(16000);
  expect([44, 46, 48, 50].map(at => view.getInt16(at, true))).toEqual([0, 32767, -32768, 32767]);
});
