import { expect, it } from "vitest";
import { diffWords } from "./wordDiff";

const kinds = (a: string, b: string) => diffWords(a, b).map(step => `${step.kind}:${step.reference ?? ""}/${step.predicted ?? ""}`);

it("finds wrong, missing and extra words, whatever the punctuation", () => {
  expect(kinds("Work hard, like this.", "work hard like that")).toEqual(["equal:Work/work", "equal:hard,/hard", "equal:like/like", "wrong:this./that"]);
  expect(kinds("one big dog", "one dog")).toEqual(["equal:one/one", "missing:big/", "equal:dog/dog"]);
  expect(kinds("dog", "the dog - barks")).toEqual(["extra:/the", "equal:dog/dog", "extra:/barks"]);
  expect(kinds("", "")).toEqual([]);
});

it("compares words of any language", () => {
  expect(kinds("ආයුබෝවන් ලෝකය", "ආයුබෝවන්")).toEqual(["equal:ආයුබෝවන්/ආයුබෝවන්", "missing:ලෝකය/"]);
});
