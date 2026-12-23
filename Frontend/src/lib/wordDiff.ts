import type { DiffStep } from "@/types/api";

const plain = (word: string) => word.toLowerCase().replace(/[^\p{L}\p{N}']/gu, "");
const wordsOf = (text: string) => text.split(/\s+/).filter(word => plain(word));

/**
 * Word by word comparison of two transcripts, for when there is no reference to score against
 * (the backend compares with the reference, and also evens out spelling variants).
 */
export function diffWords(referenceText: string, predictedText: string): DiffStep[] {
  const reference = wordsOf(referenceText);
  const predicted = wordsOf(predictedText);
  const same = (i: number, j: number) => plain(reference[i]) === plain(predicted[j]);

  // cost[i][j]: fewest changes between the words from i and from j on
  const cost = Array.from({ length: reference.length + 1 }, () => new Array<number>(predicted.length + 1).fill(0));
  for (let i = reference.length; i >= 0; i--) {
    for (let j = predicted.length; j >= 0; j--) {
      if (i === reference.length) cost[i][j] = predicted.length - j;
      else if (j === predicted.length) cost[i][j] = reference.length - i;
      else cost[i][j] = Math.min(cost[i + 1][j + 1] + (same(i, j) ? 0 : 1), cost[i + 1][j] + 1, cost[i][j + 1] + 1);
    }
  }

  const steps: DiffStep[] = [];
  let i = 0;
  let j = 0;
  while (i < reference.length || j < predicted.length) {
    const both = i < reference.length && j < predicted.length;
    if (both && cost[i][j] === cost[i + 1][j + 1] + (same(i, j) ? 0 : 1)) {
      steps.push({ kind: same(i, j) ? "equal" : "wrong", reference: reference[i++], predicted: predicted[j++] });
    } else if (i < reference.length && cost[i][j] === cost[i + 1][j] + 1) {
      steps.push({ kind: "missing", reference: reference[i++], predicted: null });
    } else {
      steps.push({ kind: "extra", reference: null, predicted: predicted[j++] });
    }
  }
  return steps;
}
