import {
  useReactTable,
  getCoreRowModel,
  getPaginationRowModel,
  getSortedRowModel,
  flexRender,
  ColumnDef,
} from "@tanstack/react-table";
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { ArrowDown, ArrowUp, ArrowUpDown, ChevronLeft, ChevronRight } from "lucide-react";
import { useEffect, useMemo, useRef } from "react";
import { rowFilename, rowId, rowValue, type DatasetRow } from "@/lib/datasetRows";
import type { UploadedFile } from "@/types/api";

export type InferenceStatus = 'idle' | 'loading' | 'done' | 'error';

/** Uploads and dataset files in one shape, so both can be listed together. */
interface AudioRow {
  id: string;
  filename: string;
  isUpload: boolean;
  duration: number;
  /** Dataset metadata; empty for uploads */
  metadata: DatasetRow;
}

interface AudioDataTableProps {
  selectedRow: string | null;
  onRowSelect: (id: string) => void;
  searchQuery: string;
  model: string;
  dataset: string; // a built-in dataset's id, or "custom:<name>"
  datasetMetadata?: DatasetRow[];
  uploadedFiles?: UploadedFile[];
  predictionMap?: Record<string, string>;
  inferenceStatus?: Record<string, InferenceStatus>;
}

const getRowId = (row: AudioRow) => row.id;

const TRANSCRIPT_COLUMNS = ["sentence", "transcript", "text", "statement"];
const EMOTION_COLUMNS = ["emotion", "label", "category"];

/** Metadata columns holding the reference the model is compared with, if the dataset has one. */
function groundTruthColumns(model: string, rows: DatasetRow[] = []): string[] | null {
  const columns = model.startsWith("whisper") ? TRANSCRIPT_COLUMNS : EMOTION_COLUMNS;
  return rows.some(row => rowValue(row, columns)) ? columns : null;
}

export const AudioDataTable = ({ selectedRow, onRowSelect, searchQuery, model, dataset, datasetMetadata, uploadedFiles, predictionMap, inferenceStatus }: AudioDataTableProps) => {
  // Uploads first, then the dataset
  const rows: AudioRow[] = useMemo(() => [
    ...(uploadedFiles ?? []).map(file => ({
      id: file.file_id,
      filename: file.filename,
      isUpload: true,
      duration: file.duration ?? 0,
      metadata: {},
    })),
    ...(datasetMetadata ?? []).map(row => ({
      id: rowId(row),
      filename: rowFilename(row),
      isUpload: false,
      duration: Number(rowValue(row, ["duration", "length"], "0")),
      metadata: row,
    })),
  ], [uploadedFiles, datasetMetadata]);

  // Searches the file name and every metadata field
  const data = useMemo(() => {
    const query = searchQuery.trim().toLowerCase();
    if (!query) return rows;
    return rows.filter(row =>
      [row.filename, ...Object.values(row.metadata)].some(value => String(value ?? "").toLowerCase().includes(query))
    );
  }, [rows, searchQuery]);

  const columns = useMemo(() => {
    const isWhisper = model.startsWith("whisper");
    const truthColumns = groundTruthColumns(model, datasetMetadata);

    const result: ColumnDef<AudioRow>[] = [
      {
        id: "filename",
        accessorFn: row => row.filename,
        header: "Filename",
        cell: ({ row }) => (
          <span className="font-mono text-xs">
            {row.original.filename}
            {row.original.isUpload && <Badge variant="outline" className="ml-2 text-[9px] font-sans">Upload</Badge>}
          </span>
        ),
      },
      {
        id: "prediction",
        accessorFn: row => predictionMap?.[row.id] || undefined,
        header: isWhisper ? "Predicted Transcript" : "Predicted Emotion",
        cell: ({ row }) => {
          const status = inferenceStatus?.[row.id];
          const prediction = predictionMap?.[row.id];
          if (status === 'loading') return <span className="text-xs text-blue-600">Loading...</span>;
          if (prediction) return <span className="text-xs">{prediction}</span>;
          if (status === 'error') return <span className="text-xs text-red-600">Failed</span>;
          return <span className="text-xs text-gray-400">{status === 'done' ? "No prediction" : "-"}</span>;
        },
      },
    ];

    if (truthColumns) {
      result.push({
        id: "ground_truth",
        accessorFn: row => rowValue(row.metadata, truthColumns) || undefined,
        header: isWhisper ? "Ground Truth Transcript" : "Ground Truth Emotion",
        cell: ({ row }) => <span className="text-xs">{rowValue(row.original.metadata, truthColumns)}</span>,
      });
    }

    result.push({
      id: "duration",
      accessorFn: row => row.duration || undefined,
      header: "Duration",
      cell: ({ row }) => row.original.duration > 0
        ? <span className="text-xs">{row.original.duration.toFixed(2)}s</span>
        : <span className="text-xs text-muted-foreground">N/A</span>,
    });

    return result;
  }, [model, datasetMetadata, predictionMap, inferenceStatus]);

  const table = useReactTable({
    data,
    columns,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
    getPaginationRowModel: getPaginationRowModel(),
    // Files without a value go last, whichever way the column is sorted
    defaultColumn: { sortUndefined: "last" },
    // Predictions arriving in the background must not send the reader back to page 1
    autoResetPageIndex: false,
    initialState: {
      pagination: {
        pageSize: 20,
      },
    },
    getRowId,
  });

  useEffect(() => table.setPageIndex(0), [table, searchQuery, dataset]);

  // A file picked elsewhere (such as in the plot) may be on another page
  const selectedRowRef = useRef<HTMLTableRowElement>(null);
  useEffect(() => {
    if (!selectedRow) return;
    const index = table.getSortedRowModel().rows.findIndex(row => row.id === selectedRow);
    if (index >= 0) table.setPageIndex(Math.floor(index / table.getState().pagination.pageSize));
    const frame = requestAnimationFrame(() => selectedRowRef.current?.scrollIntoView?.({ block: "nearest" }));
    return () => cancelAnimationFrame(frame);
  }, [table, selectedRow]);

  return (
    <div className="h-full flex flex-col">
      <div className="flex-1 overflow-auto">
        <Table>
          <TableHeader>
            {table.getHeaderGroups().map((headerGroup) => (
              <TableRow key={headerGroup.id}>
                {headerGroup.headers.map((header) => (
                  <TableHead
                    key={header.id}
                    className="h-8 text-xs"
                    aria-sort={{ asc: "ascending", desc: "descending", false: "none" }[String(header.column.getIsSorted())] as "ascending" | "descending" | "none"}
                  >
                    {header.isPlaceholder ? null : (
                      <button type="button" className="flex items-center gap-1 hover:text-foreground" onClick={header.column.getToggleSortingHandler()}>
                        {flexRender(header.column.columnDef.header, header.getContext())}
                        {header.column.getIsSorted() === "asc" ? <ArrowUp className="h-3 w-3" />
                          : header.column.getIsSorted() === "desc" ? <ArrowDown className="h-3 w-3" />
                          : <ArrowUpDown className="h-3 w-3 opacity-40" />}
                      </button>
                    )}
                  </TableHead>
                ))}
              </TableRow>
            ))}
          </TableHeader>
          <TableBody>
            {table.getRowModel().rows?.length ? (
              table.getRowModel().rows.map((row) => (
                <TableRow
                  key={row.id}
                  ref={selectedRow === row.id ? selectedRowRef : undefined}
                  data-state={selectedRow === row.id ? "selected" : undefined}
                  className="cursor-pointer hover:bg-muted/50 data-[state=selected]:bg-blue-50 data-[state=selected]:border-blue-200 data-[state=selected]:shadow-sm"
                  onClick={() => onRowSelect(row.id)}
                >
                  {row.getVisibleCells().map((cell) => (
                    <TableCell key={cell.id} className="py-2">
                      {flexRender(cell.column.columnDef.cell, cell.getContext())}
                    </TableCell>
                  ))}
                </TableRow>
              ))
            ) : (
              <TableRow>
                <TableCell colSpan={columns.length} className="h-24 text-center text-xs">
                  No results.
                </TableCell>
              </TableRow>
            )}
          </TableBody>
        </Table>
      </div>
      
      {/* Pagination */}
      <div className="border-t panel-border p-2 flex items-center justify-between">
        <div className="text-xs text-muted-foreground">
          Page {table.getState().pagination.pageIndex + 1} of {Math.max(1, table.getPageCount())}
        </div>
        <div className="flex items-center gap-1">
          <Button
            variant="outline"
            size="sm"
            className="h-6 w-6 p-0"
            onClick={() => table.previousPage()}
            disabled={!table.getCanPreviousPage()}
          >
            <ChevronLeft className="h-3 w-3" />
          </Button>
          <Button
            variant="outline"
            size="sm"
            className="h-6 w-6 p-0"
            onClick={() => table.nextPage()}
            disabled={!table.getCanNextPage()}
          >
            <ChevronRight className="h-3 w-3" />
          </Button>
        </div>
      </div>
    </div>
  );
};
