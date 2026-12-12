// Turn pasted CSV text (header row + numeric rows) into {column: numbers[]}.
// Runs in the browser; the backend still validates everything again.

const MAX_COLUMNS = 20;
const MAX_ROWS = 10000;

export function csvToColumns(text: string): Record<string, number[]> {
  const lines = text
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (lines.length < 2) {
    throw new Error("CSV-la header row + kurainthadhu oru data row venum.");
  }
  const header = lines[0].split(",").map((name) => name.trim());
  if (header.some((name) => name === "")) {
    throw new Error("Header-la empty column name irukku.");
  }
  if (new Set(header).size !== header.length) {
    throw new Error("Header-la same column name rendu thadavai irukku.");
  }
  if (header.length < 2 || header.length > MAX_COLUMNS) {
    throw new Error(`Columns 2 mudhal ${MAX_COLUMNS} varaikkum irukkalam.`);
  }
  if (lines.length - 1 > MAX_ROWS) {
    throw new Error(`Rows ${MAX_ROWS} ku mela irukka koodadhu.`);
  }

  const columns: Record<string, number[]> = {};
  for (const name of header) {
    columns[name] = [];
  }
  for (let i = 1; i < lines.length; i += 1) {
    const cells = lines[i].split(",").map((cell) => cell.trim());
    if (cells.length !== header.length) {
      throw new Error(`Row ${i + 1}-la ${cells.length} values irukku, ${header.length} venum.`);
    }
    for (let j = 0; j < header.length; j += 1) {
      const value = Number(cells[j]);
      if (cells[j] === "" || !Number.isFinite(value)) {
        throw new Error(`Row ${i + 1}, column "${header[j]}": number illa.`);
      }
      columns[header[j]].push(value);
    }
  }
  return columns;
}

// JSON with 2-space indent, but number lists stay on one line (data columns stay readable).
export function compactJson(value: unknown): string {
  return JSON.stringify(value, null, 2).replace(
    /\[\s*(-?\d[^[\]{}"]*?)\s*\]/g,
    (_match: string, inner: string) => `[${inner.replace(/\s*\n\s*/g, " ")}]`,
  );
}

// Put the columns into the JSON problem text of the current tab.
export function mergeColumns(jsonText: string, columns: Record<string, number[]>): string {
  let base: Record<string, unknown> = {};
  try {
    const parsed: unknown = JSON.parse(jsonText);
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) {
      base = parsed as Record<string, unknown>;
    }
  } catch {
    // the current text is not valid JSON: start from an empty problem
  }
  return compactJson({ ...base, columns });
}