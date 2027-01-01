import { Fragment, type ReactNode } from "react";

interface AnswerTextProps {
  text: string;
  /** What to show for the source with this number */
  renderSource: (number: number) => ReactNode;
}

// Bold, italics, code and references such as [1] or [1, 2]. Links stay plain text: they would come from a model.
const INLINE = /(\*\*[^*\n]+\*\*|\*[^*\s][^*\n]*\*|`[^`\n]+`|\[\d+(?:\s*,\s*\d+)*\])/g;

const cells = (line: string) => line.trim().replace(/^\||\|$/g, "").split("|").map(cell => cell.trim());
const BULLET = /^\s*[-*•]\s+/;
const NUMBERED = /^\s*\d+[.)]\s+/;
const HEADING = /^\s*#{1,6}\s+/;
const isRow = (line: string | undefined) => !!line && line.trim().startsWith("|");
const isDivider = (line: string | undefined) => !!line && /^\s*\|?[\s:|-]*-[\s:|-]*$/.test(line) && line.includes("|");

/** An answer with the little formatting that language models use. Everything else is shown as it was written. */
export const AnswerText = ({ text, renderSource }: AnswerTextProps) => {
  const inline = (part: string): ReactNode => part.split(INLINE).map((piece, i) => {
    if (i % 2 === 0) return piece;
    if (piece.startsWith("**")) return <strong key={i}>{inline(piece.slice(2, -2))}</strong>;
    if (piece.startsWith("*")) return <em key={i}>{piece.slice(1, -1)}</em>;
    if (piece.startsWith("`")) return <code key={i} className="rounded bg-muted px-1 font-mono">{piece.slice(1, -1)}</code>;
    return <Fragment key={i}>{piece.slice(1, -1).split(",").map(number => <Fragment key={number}>{renderSource(Number(number))}</Fragment>)}</Fragment>;
  });

  const lines = text.split("\n");
  const blocks: ReactNode[] = [];
  for (let i = 0; i < lines.length;) {
    const start = i;
    const take = (belongs: (line: string) => boolean) => {
      while (i < lines.length && belongs(lines[i])) i++;
      return lines.slice(start, i);
    };
    if (!lines[i].trim()) {
      i++;
    } else if (isRow(lines[i]) && isDivider(lines[i + 1])) {
      const [head, , ...body] = take(isRow);
      blocks.push(
        <div key={start} className="overflow-x-auto">
          <table className="w-full border-collapse">
            <thead><tr>{cells(head).map((cell, c) => <th key={c} className="border-b border-border py-1 pr-3 text-left font-medium">{inline(cell)}</th>)}</tr></thead>
            <tbody>{body.map((row, r) => <tr key={r}>{cells(row).map((cell, c) => <td key={c} className="border-b border-border py-1 pr-3 align-top">{inline(cell)}</td>)}</tr>)}</tbody>
          </table>
        </div>);
    } else if (HEADING.test(lines[i])) {
      blocks.push(<p key={start} className="mb-0 text-xs font-semibold">{inline(lines[i++].replace(HEADING, ""))}</p>);
    } else if (BULLET.test(lines[i]) || NUMBERED.test(lines[i])) {
      const mark = BULLET.test(lines[i]) ? BULLET : NUMBERED;
      const List = mark === BULLET ? "ul" : "ol";
      const items = take(line => mark.test(line));
      blocks.push(
        <List key={start} start={mark === NUMBERED ? parseInt(items[0]) : undefined} className={`space-y-0.5 pl-4 ${mark === BULLET ? "list-disc" : "list-decimal"}`}>
          {items.map((item, n) => <li key={n}>{inline(item.replace(mark, ""))}</li>)}
        </List>);
    } else {
      const written = take(line => line.trim() !== "" && !HEADING.test(line) && !BULLET.test(line) && !NUMBERED.test(line) && !(isRow(line)));
      if (written.length === 0) written.push(lines[i++]); // a table that has only begun
      blocks.push(<p key={start} className="mb-0 whitespace-pre-line text-xs">{inline(written.join("\n"))}</p>);
    }
  }
  return <div className="space-y-2 break-words text-xs leading-relaxed">{blocks}</div>;
};
