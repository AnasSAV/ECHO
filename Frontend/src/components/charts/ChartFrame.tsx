import type { ReactNode, RefObject } from "react";
import { Image } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { HowToRead } from "@/components/common/HelpTip";
import { useChartColors } from "@/lib/chartColors";
import { downloadPng } from "@/lib/exports";

interface ChartFrameProps {
  title: string;
  svgRef: RefObject<SVGSVGElement>;
  filename: string;
  /** How to read the chart, in a few plain sentences */
  help?: ReactNode;
  children: ReactNode;
}

/** Title of a chart, with an explanation and a button that saves the drawing. */
export const ChartFrame = ({ title, svgRef, filename, help, children }: ChartFrameProps) => {
  const { surface } = useChartColors();
  return (
    <figure className="space-y-1">
      <div className="flex flex-wrap items-center gap-x-3">
        <figcaption className="text-xs font-medium">{title}</figcaption>
        {help && <HowToRead chart={title}>{help}</HowToRead>}
        <Button
          size="sm" variant="ghost" className="ml-auto h-6 px-2 text-muted-foreground print:hidden"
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
