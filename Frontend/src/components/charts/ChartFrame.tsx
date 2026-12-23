import type { ReactNode, RefObject } from "react";
import { Image } from "lucide-react";
import { toast } from "sonner";
import { Button } from "@/components/ui/button";
import { downloadPng } from "@/lib/exports";

interface ChartFrameProps {
  title: string;
  svgRef: RefObject<SVGSVGElement>;
  filename: string;
  children: ReactNode;
}

/** Title of a chart, with a button that saves the drawing. */
export const ChartFrame = ({ title, svgRef, filename, children }: ChartFrameProps) => (
  <figure className="space-y-1">
    <div className="flex items-center justify-between">
      <figcaption className="text-xs font-medium">{title}</figcaption>
      <Button
        size="sm" variant="ghost" className="h-6 px-2 text-[11px] text-muted-foreground print:hidden"
        aria-label={`Save as PNG: ${title}`}
        onClick={() => svgRef.current && downloadPng(svgRef.current, `${filename}.png`)
          .catch(error => toast.error(`Could not save the chart: ${error instanceof Error ? error.message : error}`))}
      >
        <Image className="h-3 w-3 mr-1" />PNG
      </Button>
    </div>
    {children}
  </figure>
);
