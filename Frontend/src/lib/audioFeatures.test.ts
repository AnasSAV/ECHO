import { describe, expect, it } from "vitest";
import { AUDIO_FEATURE_EXPLANATIONS, getFeatureExplanation, getOrdinal } from "./audioFeatures";

describe("getOrdinal", () => {
  it("spells out the first twenty", () => {
    expect(getOrdinal(1)).toBe("First");
    expect(getOrdinal(13)).toBe("Thirteenth");
    expect(getOrdinal(20)).toBe("Twentieth");
  });

  it("uses numeric suffixes past twenty", () => {
    expect(getOrdinal(21)).toBe("21st");
    expect(getOrdinal(22)).toBe("22nd");
    expect(getOrdinal(23)).toBe("23rd");
    expect(getOrdinal(24)).toBe("24th");
  });
});

describe("getFeatureExplanation", () => {
  it("returns the explanation for a known feature", () => {
    expect(getFeatureExplanation("spectral_centroid")).toBe(AUDIO_FEATURE_EXPLANATIONS.spectral_centroid);
  });

  it("normalises case and separators", () => {
    expect(getFeatureExplanation("Spectral-Centroid")).toBe(AUDIO_FEATURE_EXPLANATIONS.spectral_centroid);
  });

  it("describes numbered features beyond the listed ones", () => {
    expect(getFeatureExplanation("mfcc_14")).toMatch(/^Fourteenth Mel-frequency cepstral coefficient/);
  });

  it("handles an empty name", () => {
    expect(getFeatureExplanation("")).toBe("Unknown audio feature.");
  });
});
