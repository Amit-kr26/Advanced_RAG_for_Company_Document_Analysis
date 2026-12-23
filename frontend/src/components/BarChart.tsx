import { compact } from "../format";

interface Bar { label: string; value: number; highlight?: boolean }

const ROW = 30;
const LABEL = 150;
const PLOT = 330;

/** Horizontal single-hue bars with direct labels. Negative values grow left from a shared zero line. */
export default function BarChart({ bars, label, format = compact }: { bars: Bar[]; label: string; format?: (v: number) => string }) {
  const min = Math.min(0, ...bars.map((b) => b.value));
  const max = Math.max(0, ...bars.map((b) => b.value));
  const scale = PLOT / (max - min || 1);
  const zero = LABEL - min * scale;
  const anyHighlight = bars.some((b) => b.highlight);
  return (
    <svg className="chart" viewBox={`0 0 ${LABEL + PLOT + 80} ${bars.length * ROW}`} role="img" aria-label={label}>
      {bars.map((bar, i) => {
        const width = Math.max(2, Math.abs(bar.value) * scale);
        const x = bar.value < 0 ? zero - width : zero;
        return (
          <g key={bar.label}>
            <title>{`${bar.label}: ${bar.value.toLocaleString("en-US")}`}</title>
            <text x={LABEL - 10} y={i * ROW + 19} textAnchor="end">{bar.label}</text>
            <rect x={x} y={i * ROW + 6} width={width} height={18} rx={3} className={anyHighlight && !bar.highlight ? "bar dim" : "bar"} />
            <text x={Math.max(zero, x + width) + 8} y={i * ROW + 19} className="num">{format(bar.value)}</text>
          </g>
        );
      })}
      <line x1={zero} x2={zero} y1={0} y2={bars.length * ROW} className="axis" />
    </svg>
  );
}
