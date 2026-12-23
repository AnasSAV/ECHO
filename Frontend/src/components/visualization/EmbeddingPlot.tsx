import { useEffect, useState, useCallback, useMemo } from "react";
import type { Data, Layout, PlotMouseEvent, PlotSelectionEvent, ScatterData } from "plotly.js";
import Plot from "./Plot";
import { useChartColors } from "@/lib/chartColors";
import type { Coloring } from "@/lib/plotColors";
import { JobStatus } from "@/components/common/JobStatus";
import { useEmbedding } from "../../contexts/EmbeddingContext";
import { Button } from "@/components/ui/button";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { ZoomIn, ZoomOut, RotateCcw, Layers3, Target } from "lucide-react";

interface EmbeddingPlotProps {
  selectedMethod?: string;
  is3D?: boolean;
  onPointSelect?: (filename: string) => void;
  onAngleRangeSelect?: (selectedFiles: string[]) => void;
  selectedFile?: string | null;
  selectionMode?: 'box' | 'lasso';
  onSelectionChange?: (selectedFiles: string[]) => void;
  coloring?: Coloring | null;
  /** Group to show on its own */
  isolatedGroup?: string | null;
}

// 2D and 3D markers are drawn from the same description; only the trace type and z differ
type MarkerTrace = Partial<ScatterData> & { z?: number[] };
const traceType = (is3D: boolean) => (is3D ? 'scatter3d' : 'scatter') as 'scatter';

/** `#rrggbb` with an opacity: 3D plots accept one opacity per trace, but any colour per point. */
const withAlpha = (hex: string, alpha: number) =>
  `rgba(${[1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16)).join(', ')}, ${alpha})`;

type PlaneType = 'none' | 'xy' | 'xz' | 'yz';

// Calculate angle between point and selected plane relative to origin (0,0,0)
const calculateAngleToPlane = (x: number, y: number, z: number, plane: PlaneType): number => {
  if (plane === 'none') return 0;
  
  const point = [x, y, z];
  const origin = [0, 0, 0];
  
  // Calculate vector from origin to point
  const vector = [x - origin[0], y - origin[1], z - origin[2]];
  const vectorMagnitude = Math.sqrt(vector[0]**2 + vector[1]**2 + vector[2]**2);
  
  if (vectorMagnitude === 0) return 0; // Point at origin
  
  // Define plane normal vectors
  let planeNormal: number[];
  switch (plane) {
    case 'xy': planeNormal = [0, 0, 1]; break; // Z axis (normal to XY plane)
    case 'xz': planeNormal = [0, 1, 0]; break; // Y axis (normal to XZ plane)  
    case 'yz': planeNormal = [1, 0, 0]; break; // X axis (normal to YZ plane)
    default: planeNormal = [0, 0, 1]; break;
  }
  
  // Calculate dot product
  const dotProduct = vector[0] * planeNormal[0] + vector[1] * planeNormal[1] + vector[2] * planeNormal[2];
  
  // Calculate angle between vector and plane normal (0° = perpendicular to plane, 90° = in plane)
  const angleToNormal = Math.acos(Math.abs(dotProduct) / vectorMagnitude) * (180 / Math.PI);
  
  // Convert to angle from plane (90° - angle to normal)
  return 90 - angleToNormal;
};

// Raw file names of the clicked or selected points (their text is HTML-formatted).
// The origin marker is a point too, but has no file.
const pointFilenames = (points: Array<{ customdata?: unknown }>) =>
  points.flatMap(point => Array.isArray(point.customdata) ? [String(point.customdata[0])] : []);

// Separate component for the actual plot content
interface EmbeddingPlotContentProps {
  selectedMethod: string;
  is3D: boolean;
  onPointSelect?: (filename: string) => void;
  onAngleRangeSelect?: (selectedFiles: string[]) => void;
  selectedFile?: string | null;
  selectionMode?: 'box' | 'lasso';
  onSelectionChange?: (selectedFiles: string[]) => void;
  coloring?: Coloring | null;
  /** Group to show on its own */
  isolatedGroup?: string | null;
}

const EmbeddingPlotContent = ({ selectedMethod, is3D, onPointSelect, onAngleRangeSelect, selectedFile, selectionMode = 'box', onSelectionChange, coloring = null, isolatedGroup = null }: EmbeddingPlotContentProps) => {
  const { embeddingData, isLoading, error, progress, cancel } = useEmbedding();
  const colors = useChartColors();
  const [selectedPlane, setSelectedPlane] = useState<PlaneType>('none');
  const [angleMin, setAngleMin] = useState<number>(40);
  const [angleMax, setAngleMax] = useState<number>(50);

  // Reset plane selection when switching to 2D
  useEffect(() => {
    if (!is3D) {
      setSelectedPlane('none');
    }
  }, [is3D]);

  // Handle point selection
  const handlePointClick = useCallback((event: Readonly<PlotMouseEvent>) => {
    const [filename] = pointFilenames(event.points ?? []);
    if (filename) onPointSelect?.(filename);
  }, [onPointSelect]);

  // Handle 2D box/lasso selection
  const handleSelection = useCallback((event: Readonly<PlotSelectionEvent>) => {
    // Redrawing the plot also sends this event, with no points and no selected area:
    // only the user's own box or lasso may change the selection
    if (is3D || !(event?.range || event?.lassoPoints)) return;
    onSelectionChange?.(pointFilenames(event.points ?? []));
  }, [is3D, onSelectionChange]);

  // Handle deselection
  const handleDeselect = useCallback(() => {
    if (!is3D && onSelectionChange) {
      onSelectionChange([]);
    }
  }, [is3D, onSelectionChange]);

  // Coordinates of the reduced embeddings, if any have been computed
  const getPlotData = () => {
    if (embeddingData && embeddingData.reduced_embeddings && embeddingData.reduced_embeddings.length > 0) {
      const x = embeddingData.reduced_embeddings.map(point => point.coordinates[0]);
      const y = embeddingData.reduced_embeddings.map(point => point.coordinates[1]);
      const z = is3D && embeddingData.reduced_embeddings[0].coordinates.length > 2 
        ? embeddingData.reduced_embeddings.map(point => point.coordinates[2]) 
        : undefined;
      const text = embeddingData.reduced_embeddings.map(point => point.filename);
      
      return { x, y, z, text };
    }
    
    // No embeddings yet: plot nothing rather than invented points
    const empty = { x: [] as number[], y: [] as number[], text: [] as string[] };
    return is3D ? { ...empty, z: [] as number[] } : empty;
  };

  // Create transparent plane surfaces for 3D visualization
  const createPlane = (planeType: PlaneType, bounds: { x: [number, number], y: [number, number], z: [number, number] }): Data | null => {
    if (!is3D || planeType === 'none') return null;

    // Make bounds bigger for more visible plane
    const [xMin, xMax] = [bounds.x[0] * 1.3, bounds.x[1] * 1.3];
    const [yMin, yMax] = [bounds.y[0] * 1.3, bounds.y[1] * 1.3];
    const [zMin, zMax] = [bounds.z[0] * 1.3, bounds.z[1] * 1.3];

    const planeAlpha = 0.35; // Increased opacity (35% instead of 20%)
    
    switch (planeType) {
      case 'xy': // X-Y plane through origin (Z = 0)
        return {
          type: 'surface' as const,
          x: [[xMin, xMax], [xMin, xMax]],
          y: [[yMin, yMin], [yMax, yMax]],
          z: [[0, 0], [0, 0]], // Always pass through Z = 0 (origin)
          opacity: planeAlpha,
          colorscale: [[0, 'rgba(59, 130, 246, 0.5)'], [1, 'rgba(59, 130, 246, 0.5)']], // Blue with higher opacity
          showscale: false,
          hoverinfo: 'skip',
          name: 'X-Y Plane (Z=0)'
        };
      case 'xz': // X-Z plane through origin (Y = 0)
        return {
          type: 'surface' as const,
          x: [[xMin, xMax], [xMin, xMax]],
          y: [[0, 0], [0, 0]], // Always pass through Y = 0 (origin)
          z: [[zMin, zMin], [zMax, zMax]],
          opacity: planeAlpha,
          colorscale: [[0, 'rgba(16, 185, 129, 0.5)'], [1, 'rgba(16, 185, 129, 0.5)']], // Green with higher opacity
          showscale: false,
          hoverinfo: 'skip',
          name: 'X-Z Plane (Y=0)'
        };
      case 'yz': // Y-Z plane through origin (X = 0)
        return {
          type: 'surface' as const,
          x: [[0, 0], [0, 0]], // Always pass through X = 0 (origin)
          y: [[yMin, yMax], [yMin, yMax]],
          z: [[zMin, zMin], [zMax, zMax]],
          opacity: planeAlpha,
          colorscale: [[0, 'rgba(239, 68, 68, 0.5)'], [1, 'rgba(239, 68, 68, 0.5)']], // Red with higher opacity
          showscale: false,
          hoverinfo: 'skip',
          name: 'Y-Z Plane (X=0)'
        };
      default:
        return null;
    }
  };

  // Select points based on angle range - memoized to prevent unnecessary recalculations
  const selectedByAngle = useMemo(() => {
    if (!is3D || selectedPlane === 'none' || !embeddingData?.reduced_embeddings) {
      return [];
    }

    return embeddingData.reduced_embeddings
      .filter(point => {
        if (point.coordinates.length < 3) return false;
        
        const [x, y, z] = point.coordinates;
        const angle = calculateAngleToPlane(x, y, z, selectedPlane);
        
        return angle >= angleMin && angle <= angleMax;
      })
      .map(point => point.filename);
  }, [is3D, selectedPlane, embeddingData, angleMin, angleMax]);

  useEffect(() => {
    onAngleRangeSelect?.(selectedByAngle);
  }, [selectedByAngle, onAngleRangeSelect]);

  const plotData = getPlotData();
  const { x, y, text } = plotData;
  const z = 'z' in plotData ? plotData.z : undefined;

  // Calculate bounds for plane creation
  const bounds = x.length > 0 ? {
    x: [Math.min(...x) * 1.1, Math.max(...x) * 1.1] as [number, number],
    y: [Math.min(...y) * 1.1, Math.max(...y) * 1.1] as [number, number],
    z: z && z.length > 0 ? [Math.min(...z) * 1.1, Math.max(...z) * 1.1] as [number, number] : [0, 0] as [number, number]
  } : { x: [0, 0] as [number, number], y: [0, 0] as [number, number], z: [0, 0] as [number, number] };

  if (isLoading) {
    return (
      <div className="h-full flex items-center justify-center">
        <JobStatus className="w-full max-w-xs" label="Computing embeddings" done={progress?.done} total={progress?.total} onCancel={cancel} />
      </div>
    );
  }

  if (error) {
    return (
      <div className="h-full flex items-center justify-center p-4">
        <div className="text-xs text-red-600 text-center">
          <div className="font-medium">Error loading embeddings</div>
          <div className="mt-1">{error}</div>
        </div>
      </div>
    );
  }

  if (x.length === 0) {
    return (
      <div className="h-full flex items-center justify-center p-4">
        <div className="text-xs text-muted-foreground text-center">
          No embeddings to plot yet. Select files and run an embedding analysis.
        </div>
      </div>
    );
  }

  // Create marker sizes based on selection
  const markerSizes = text.map(filename => {
    if (selectedFile === filename) return 12; // Currently selected file (medium-large)
    if (selectedByAngle.includes(filename)) return 8; // Angle range selected (medium)
    return 6; // Default (smaller)
  });

  const groupOf = (filename: string) =>
    coloring?.kind === "groups" ? coloring.groups[coloring.groupOf[filename]] : undefined;

  const markerColors = text.map(filename => {
    if (selectedByAngle.includes(filename)) return colors.series[7]; // Red for angle selected
    if (!coloring) return colors.series[0];
    return groupOf(filename)?.color ?? colors.none;
  });
  const markerSymbols = text.map(filename => groupOf(filename)?.symbol ?? 'circle');
  // The selected file keeps its colour and gets an outline
  const outlineWidths = text.map(filename => selectedFile === filename ? 3 : 0);

  const markerOpacities = text.map(filename => {
    if (selectedFile === filename) return 1.0;
    if (isolatedGroup && groupOf(filename)?.name !== isolatedGroup) return 0.08;
    // Angle selection fades the rest, more in 3D where points hide each other
    if (selectedByAngle.length > 0) return selectedByAngle.includes(filename) ? 0.9 : is3D ? 0.1 : 0.45;
    return 0.8;
  });

  // Create traces array - start with main scatter plot
  const traces: Data[] = [];

  // Create hover text with angle information
  const hoverText = text.map((filename, index) => {
    let baseText = `<b>${filename}</b>`;
    const value = coloring?.kind === "scale" ? coloring.valueOf[filename] : groupOf(filename)?.name;
    if (coloring && value !== undefined) baseText += `<br>${coloring.label}: ${value}`;
    
    // Add angle information if this point is selected by angle range and in 3D mode
    if (is3D && selectedPlane !== 'none' && selectedByAngle.includes(filename) && z) {
      const [px, py, pz] = [x[index], y[index], z[index]];
      const angle = calculateAngleToPlane(px, py, pz, selectedPlane);
      baseText += `<br>Angle: ${angle.toFixed(1)}°`;
      baseText += `<br>Plane: ${selectedPlane.toUpperCase()}`;
    }
    
    return baseText;
  });

  // Create main trace data
  const traceData: MarkerTrace = {
    x: x,
    y: y,
    mode: 'markers',
    type: traceType(is3D),
    marker: {
      size: markerSizes,
      symbol: markerSymbols,
      ...(coloring?.kind === "scale" && selectedByAngle.length === 0
        ? {
            color: text.map(filename => coloring.valueOf[filename] ?? null),
            colorscale: colors.points.map((color, i) => [i / 2, color] as [number, string]),
            showscale: true,
            colorbar: { title: { text: coloring.label, side: 'right' as const }, thickness: 10, len: 0.6, outlinewidth: 0 },
          }
        : { color: is3D ? markerColors.map((color, i) => withAlpha(color, markerOpacities[i])) : markerColors, showscale: false }),
      line: {
        width: is3D ? 0 : outlineWidths,
        color: colors.emphasis
      },
      opacity: is3D ? 1 : markerOpacities // Use dynamic opacity array
    },
    text: hoverText,
    customdata: text.map(filename => [filename]),
  };

  // Add Z coordinate for 3D plots
  if (is3D && z) {
    traceData.z = z;
    traceData.hovertemplate = '%{text}<extra></extra>';
  } else {
    traceData.hovertemplate = '%{text}<extra></extra>';
  }

  traces.push(traceData);

  // Add origin point (0,0,0) highlight for 3D plots or (0,0) for 2D plots
  const originTrace: MarkerTrace = {
    x: [0],
    y: [0],
    mode: 'markers',
    type: traceType(is3D),
    marker: {
      size: is3D ? 5 : 4, // Slightly smaller to match the new scale
      color: colors.emphasis,
      symbol: 'diamond',
      line: {
        width: 1, // Thinner outline
        color: colors.surface
      },
      opacity: 0.8 // Slightly transparent
    },
    text: [is3D ? 'Origin (0,0,0)' : 'Origin (0,0)'],
    hovertemplate: is3D ? '<b>Origin (0,0,0)</b><extra></extra>' : '<b>Origin (0,0)</b><extra></extra>',
    name: 'Origin',
    showlegend: false
  };

  if (is3D) {
    originTrace.z = [0];
  }

  traces.push(originTrace);

  // Add plane if selected and in 3D mode
  if (is3D && selectedPlane !== 'none') {
    const planeTrace = createPlane(selectedPlane, bounds);
    if (planeTrace) {
      traces.push(planeTrace);
    }
  }

  // Layout configuration
  const layout: Partial<Layout> = {
    autosize: true,
    margin: { l: 35, r: 35, t: 35, b: 35 },
    plot_bgcolor: colors.surface,
    paper_bgcolor: colors.surface,
    showlegend: false,
    font: {
      size: 12,
      color: colors.ink
    },
    dragmode: is3D ? 'orbit' : (selectionMode === 'box' ? 'select' : 'lasso'),
    hovermode: 'closest',
    uirevision: "keep" // Constant value maintains UI state on data updates
  };

  if (is3D) {
    // 3D scene configuration
    layout.scene = {
      xaxis: {
        showgrid: false, // Remove grid lines
        gridcolor: colors.grid,
        showticklabels: false,
        title: { text: 'X', font: { size: 12 } },
        backgroundcolor: colors.surface,
        showspikes: false,
        zeroline: false, // Remove zero line
        showline: false  // Remove axis line
      },
      yaxis: {
        showgrid: false, // Remove grid lines
        gridcolor: colors.grid,
        showticklabels: false,
        title: { text: 'Y', font: { size: 12 } },
        backgroundcolor: colors.surface,
        showspikes: false,
        zeroline: false, // Remove zero line
        showline: false  // Remove axis line
      },
      zaxis: {
        showgrid: false, // Remove grid lines
        gridcolor: colors.grid,
        showticklabels: false,
        title: { text: 'Z', font: { size: 12 } },
        backgroundcolor: colors.surface,
        showspikes: false,
        zeroline: false, // Remove zero line
        showline: false  // Remove axis line
      },
      bgcolor: colors.surface,
      camera: {
        eye: { x: 1.5, y: 1.5, z: 1.5 },
        center: { x: 0, y: 0, z: 0 },
        up: { x: 0, y: 0, z: 1 }
      },
      aspectmode: 'cube',
      dragmode: 'orbit'
    };
  } else {
    // 2D axis configuration with enhanced zoom support
    layout.xaxis = {
      showgrid: true,
      gridcolor: colors.grid,
      showticklabels: false,
      title: { text: 'X', font: { size: 12 } },
      zeroline: true,
      zerolinecolor: colors.axis,
      zerolinewidth: 1,
      fixedrange: false // Allow zoom
    };
    layout.yaxis = {
      showgrid: true,
      gridcolor: colors.grid,
      showticklabels: false,
      title: { text: 'Y', font: { size: 12 } },
      zeroline: true,
      zerolinecolor: colors.axis,
      zerolinewidth: 1,
      fixedrange: false // Allow zoom
    };
  }

  // Add compact annotation
  if (embeddingData) {
    layout.annotations = [{
      text: `${embeddingData.total_files} files • ${is3D ? '3D' : '2D'}`,
      xref: 'paper',
      yref: 'paper',
      x: 0.02,
      y: 0.98,
      xanchor: 'left',
      yanchor: 'top',
      font: { size: 12, color: colors.muted },
      showarrow: false,
      bgcolor: withAlpha(colors.surface, 0.8),
      bordercolor: colors.grid,
      borderwidth: 1,
      borderpad: 2
    }];
  }

  return (
    <div className="w-full h-full min-h-0 relative">
      {/* Plane Selection Controls - Only show in 3D mode */}
      {is3D && (
        <div className="absolute top-2 right-2 z-10 bg-card/95 backdrop-blur-sm border border-gray-200 rounded-md p-2 shadow-sm">
          {/* Plane Selection */}
          <div className="flex items-center gap-2 mb-2">
            <Layers3 className="h-3 w-3 text-gray-600" />
            <span className="text-xs text-gray-600 font-medium">Plane:</span>
            <Select
              value={selectedPlane}
              onValueChange={(value: PlaneType) => setSelectedPlane(value)}
            >
              <SelectTrigger aria-label="Plane" className="w-20 h-6 text-xs border-gray-300 hover:border-gray-400 transition-colors">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectItem value="none">None</SelectItem>
                <SelectItem value="xy">X-Y</SelectItem>
                <SelectItem value="xz">X-Z</SelectItem>
                <SelectItem value="yz">Y-Z</SelectItem>
              </SelectContent>
            </Select>
          </div>
          
          {/* Angle Range Selector */}
          {selectedPlane !== 'none' && (
            <div className="space-y-2 pt-2 border-t border-gray-200">
              <div className="flex items-center gap-1">
                <Target className="h-3 w-3 text-gray-600" />
                <span className="text-xs text-gray-600 font-medium">Angle Range:</span>
              </div>
              
              <div className="flex items-center gap-1">
                <Input
                  type="number"
                  min="0"
                  max="90"
                  step="1"
                  value={angleMin}
                  aria-label="Smallest angle in degrees"
                  onChange={(e) => setAngleMin(Number(e.target.value))}
                  className="w-14 h-6 text-xs text-center px-1"
                />
                <span className="text-xs text-gray-500">-</span>
                <Input
                  type="number"
                  min="0"
                  max="90"
                  step="1"
                  value={angleMax}
                  aria-label="Largest angle in degrees"
                  onChange={(e) => setAngleMax(Number(e.target.value))}
                  className="w-14 h-6 text-xs text-center px-1"
                />
                <span className="text-xs text-gray-500">°</span>
              </div>
              
              {selectedByAngle.length > 0 && (
                <div className="text-xs text-red-600 bg-red-50 px-2 py-1 rounded">
                  {selectedByAngle.length} points selected
                </div>
              )}
            </div>
          )}
          
          {selectedPlane !== 'none' && (
            <div className="text-xs text-gray-500 mt-1">
              {selectedPlane === 'xy' && 'Blue plane: X-Y (Z=0)'}
              {selectedPlane === 'xz' && 'Green plane: X-Z (Y=0)'}
              {selectedPlane === 'yz' && 'Red plane: Y-Z (X=0)'}
            </div>
          )}
        </div>
      )}
      
      <Plot
        data={traces}
        layout={layout}
        onClick={handlePointClick}
        onSelected={handleSelection}
        onDeselect={handleDeselect}
        config={{
          displayModeBar: false, // Hide the mode bar completely
          displaylogo: false,
          responsive: true,
          autosizable: true,
          scrollZoom: true,
          doubleClick: 'reset+autosize',
          showTips: false, // Hide hover tips,
          toImageButtonOptions: {
            format: 'png',
            filename: `embeddings_${selectedMethod}_${is3D ? '3D' : '2D'}${selectedPlane !== 'none' ? `_${selectedPlane}` : ''}`,
            height: 800,
            width: 800,
            scale: 2
          }
        }}
        style={{ width: '100%', height: '100%' }}
        useResizeHandler={true}
      />
    </div>
  );
};

export const EmbeddingPlot = ({ selectedMethod = "pca", is3D = false, onPointSelect, onAngleRangeSelect, selectedFile, selectionMode = 'box', onSelectionChange, coloring = null, isolatedGroup = null }: EmbeddingPlotProps) => {
  return (
    <div className="w-full h-full min-h-0 relative">
      <EmbeddingPlotContent
        selectedMethod={selectedMethod}
        is3D={is3D}
        onPointSelect={onPointSelect}
        onAngleRangeSelect={onAngleRangeSelect}
        selectedFile={selectedFile}
        selectionMode={selectionMode}
        onSelectionChange={onSelectionChange}
        coloring={coloring}
        isolatedGroup={isolatedGroup}
      />
    </div>
  );
};