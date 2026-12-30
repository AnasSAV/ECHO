import { render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { AnswerText } from "./AnswerText";

const show = (text: string) => render(<AnswerText text={text} renderSource={n => <b data-testid="source">{n}</b>} />).container;

it("formats lists, tables, bold text and sources", () => {
  const page = show("## Result\nIt is **good** [1, 2].\n\n- one `x`\n- two\n\n1. first\n2. second\n\n| a | b |\n|---|---|\n| 1 | *2* |\n");
  expect(page.querySelectorAll("ul li")).toHaveLength(2);
  expect(page.querySelectorAll("ol li")).toHaveLength(2);
  expect([...page.querySelectorAll("th, td")].map(cell => cell.textContent)).toEqual(["a", "b", "1", "2"]);
  expect(page.querySelector("strong")).toHaveTextContent("good");
  expect(screen.getAllByTestId("source").map(source => source.textContent)).toEqual(["1", "2"]);
});

it("never makes elements or links out of an answer", () => {
  const page = show("<img src=x onerror=alert(1)> [click](javascript:alert(1)) https://example.com");
  expect(page.querySelectorAll("img, a, script")).toHaveLength(0);
  expect(page).toHaveTextContent("<img src=x onerror=alert(1)> [click](javascript:alert(1)) https://example.com");
});

it("shows every beginning of an answer", () => {
  const text = "| a | b |\n|---|---|\n| 1 | 2 |\n\n- **x\n\n5 * 3 | 2";
  for (let i = 0; i <= text.length; i++) expect(() => show(text.slice(0, i))).not.toThrow();
});
