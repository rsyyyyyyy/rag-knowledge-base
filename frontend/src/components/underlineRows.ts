type Rect = [number, number, number, number];

export function underlineRows(rects: readonly Rect[]): Rect[] {
  return textRows(rects, 0.6);
}

// PDF text annotations include nested spans, while citation evidence is often
// one box per word. Only coalesce neighbouring boxes on the same line.
export function citationRows(rects: readonly Rect[]): Rect[] {
  return textRows(rects, 0.85);
}

function textRows(rects: readonly Rect[], maxGap: number): Rect[] {
  const lines: { center: number; height: number; top: number; bottom: number; boxes: Rect[] }[] = [];
  const center = (r: Rect) => (r[1] + r[3]) / 2;
  for (const box of [...rects].sort((a, b) => center(a) - center(b))) {
    const height = box[3] - box[1];
    const line = lines.at(-1);
    if (!line || center(box) - line.center > 0.42 * Math.max(line.height, height)) {
      lines.push({ center: center(box), height, top: box[1], bottom: box[3], boxes: [box] });
    } else {
      line.top = Math.min(line.top, box[1]);
      line.bottom = Math.max(line.bottom, box[3]);
      line.height = Math.max(line.height, height);
      line.boxes.push(box);
    }
  }
  return lines.flatMap(line => {
    const spans: Rect[] = [];
    for (const box of line.boxes.sort((a,b) => a[0] - b[0])) {
      const prev = spans.at(-1);
      // Close small gaps between words without drawing across column gutters.
      if (prev && box[0] - prev[2] <= line.height * maxGap) {
        prev[2] = Math.max(prev[2], box[2]);
      } else {
        spans.push([box[0], line.top, box[2], line.bottom]);
      }
    }
    return spans;
  });
}
