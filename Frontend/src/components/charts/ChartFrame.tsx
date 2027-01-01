import type { ReactNode, RefObject } from "react";
import { Image } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { HowToRead } from "@/components/common/HelpTip";
import { AskButton } from "@/components/assistant/AskButton";
import { chartAttachment } from "@/lib/assistant";
import { useChartColors } from "@/lib/chartColors";
import { textOf } from "@/lib/chartNumbers";
import { downloadPng, type Table } from "@/lib/exports";

interface ChartFrameProps {
  title: string;
  svgRef: RefObject<SVGSVGElement>;
  filename: string;
  /** How to read the chart, in a few plain sentences */
  help?: ReactNode;
  /** The numbers that are drawn, for questions about them, and what they come to if that can be said */
  data: () => Table & { about?: string };
  children: ReactNode;
}

/** Title of a chart, with an explanation and a button that saves the drawing. */
export const ChartFrame = ({ title, svgRef, filename, help, data, children }: ChartFrameProps) => {
  const { surface } = useChartColors();
  return (
    <figure className="space-y-1">
      <div className="flex flex-wrap items-center gap-x-3">
        <figcaption className="text-xs font-medium">{title}</figcaption>
        {help && <HowToRead chart={title}>{help}</HowToRead>}
        <AskButton title={title} className="ml-auto" attachment={() => {
          const numbers = data();
          return chartAttachment(title, numbers, [numbers.about, help && `How to read it: ${textOf(help)}`].filter(Boolean).join(" "));
        }} />
        <Button
          size="sm" variant="ghost" className="h-6 px-2 text-muted-foreground print:hidden"
          aria-label={`Save as PNG: ${title}`}
          onClick={() => svgRef.current && downloadPng(svgRef.current, `${filename}.png`, surface)
            .catch(error => toast.error(`Could not save the chart: ${error instanceof Error ? error.message : error}`))}
        >
          <Image className="h-3 w-3" />PNG
        </Button>
      </div>
      {children}
    </figure>
  );
};
