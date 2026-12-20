import { useState } from 'react';

interface ConfusionMatrixProps {
  labels: ('white' | 'draw' | 'black')[];
  counts: number[][];
  rowNormalized: number[][];
}

const DISPLAY_LABEL: Record<'white' | 'draw' | 'black', string> = {
  white: 'White win',
  draw: 'Draw',
  black: 'Black win',
};

export function ConfusionMatrix({ labels, counts, rowNormalized }: ConfusionMatrixProps) {
  const [mode, setMode] = useState<'counts' | 'normalized'>('counts');

  const rowTotals = counts.map((row) => row.reduce((a, b) => a + b, 0));
  const colTotals = labels.map((_, cIdx) => counts.reduce((sum, row) => sum + row[cIdx], 0));
  const grandTotal = rowTotals.reduce((a, b) => a + b, 0);

  return (
    <div className="bg-white border border-rule p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-rule pb-4 mb-5">
        <div>
          <h3 className="font-serif text-lg font-medium text-ink">
            Held-Out Test Confusion Matrix
          </h3>
          <p className="text-xs text-ink-muted mt-0.5 tabular-nums">
            n = {grandTotal.toLocaleString()} games · Argmax predicted class vs actual outcome
          </p>
        </div>

        <div className="inline-flex bg-paper border border-rule p-0.5" role="group" aria-label="Confusion matrix display mode">
          <button
            type="button"
            onClick={() => setMode('counts')}
            className={`px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
              mode === 'counts' ? 'bg-lapis text-white' : 'text-ink-secondary hover:text-ink'
            }`}
          >
            Counts
          </button>
          <button
            type="button"
            onClick={() => setMode('normalized')}
            className={`px-3 py-1.5 text-xs font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
              mode === 'normalized' ? 'bg-lapis text-white' : 'text-ink-secondary hover:text-ink'
            }`}
          >
            Row %
          </button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-sm min-w-[440px]">
          <thead>
            <tr>
              <th className="text-left pb-3 pr-3 font-normal text-xs text-ink-muted w-32">
                Actual ↓ / Predicted →
              </th>
              {labels.map((col) => (
                <th key={col} className="pb-3 px-2 font-medium text-xs text-ink-secondary text-center">
                  {DISPLAY_LABEL[col]}
                </th>
              ))}
              <th className="pb-3 pl-3 font-medium text-xs text-ink-muted text-right w-24">
                Row total
              </th>
            </tr>
          </thead>
          <tbody>
            {labels.map((rowLabel, rIdx) => (
              <tr key={rowLabel} className="border-t border-rule">
                <th className="py-3 pr-3 text-left font-medium text-xs text-ink">
                  {DISPLAY_LABEL[rowLabel]}
                </th>
                {labels.map((colLabel, cIdx) => {
                  const val = counts[rIdx][cIdx];
                  const share = rowNormalized[rIdx][cIdx];
                  const isDiag = rIdx === cIdx;
                  const intensity = Math.max(0.04, Math.min(0.85, share));
                  const bgStyle =
                    val === 0
                      ? '#faf8f5'
                      : isDiag
                        ? `rgba(30, 58, 138, ${Math.max(0.1, intensity * 0.24).toFixed(2)})`
                        : `rgba(138, 90, 30, ${Math.max(0.06, intensity * 0.16).toFixed(2)})`;
                  return (
                    <td
                      key={colLabel}
                      className="p-1.5"
                    >
                      <div
                        className="py-4 px-2 text-center border border-rule/80"
                        style={{ backgroundColor: bgStyle }}
                      >
                        <div className="font-mono text-base font-medium text-ink tabular-nums">
                          {mode === 'counts' ? val.toLocaleString() : `${(share * 100).toFixed(1)}%`}
                        </div>
                        <div className="font-mono text-[11px] text-ink-muted tabular-nums mt-0.5">
                          {mode === 'counts' ? `${(share * 100).toFixed(1)}%` : `n = ${val.toLocaleString()}`}
                        </div>
                      </div>
                    </td>
                  );
                })}
                <td className="py-3 pl-3 text-right font-mono text-xs text-ink-secondary tabular-nums">
                  {rowTotals[rIdx].toLocaleString()}
                </td>
              </tr>
            ))}
          </tbody>
          <tfoot>
            <tr className="border-t border-rule">
              <th className="pt-3 pr-3 text-left font-normal text-xs text-ink-muted">
                Column total
              </th>
              {colTotals.map((tot, idx) => (
                <td key={labels[idx]} className="pt-3 px-2 text-center font-mono text-xs text-ink-secondary tabular-nums">
                  {tot.toLocaleString()}
                </td>
              ))}
              <td className="pt-3 pl-3 text-right font-mono text-xs font-medium text-ink tabular-nums">
                {grandTotal.toLocaleString()}
              </td>
            </tr>
          </tfoot>
        </table>
      </div>

      {/* Per-class Precision / Recall / F1 / Support table (computed from counts) */}
      <div className="mt-6 pt-5 border-t border-rule overflow-x-auto">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-3">
          <h4 className="font-serif text-sm font-medium text-ink">
            Per-Class Classification Metrics
          </h4>
          <span className="font-mono text-xs text-ink-muted tabular-nums">
            {(() => {
              const metrics = labels.map((_, idx) => {
                const tp = counts[idx][idx];
                const fp = counts.reduce((s, row) => s + row[idx], 0) - tp;
                const fn = rowTotals[idx] - tp;
                const prec = tp + fp > 0 ? tp / (tp + fp) : 0;
                const rec = tp + fn > 0 ? tp / (tp + fn) : 0;
                const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
                return { prec, rec, f1, support: rowTotals[idx] };
              });
              const macroF1 = metrics.reduce((s, m) => s + m.f1, 0) / labels.length;
              const weightedF1 =
                metrics.reduce((s, m) => s + m.f1 * m.support, 0) / Math.max(1, grandTotal);
              const balAcc = metrics.reduce((s, m) => s + m.rec, 0) / labels.length;
              return `Macro F1 ${macroF1.toFixed(4)} · Weighted F1 ${weightedF1.toFixed(4)} · Balanced acc. ${(balAcc * 100).toFixed(2)}%`;
            })()}
          </span>
        </div>

        <table className="w-full text-xs border-collapse min-w-[420px]">
          <thead>
            <tr className="border-y border-rule text-ink-muted text-left">
              <th className="py-2 pr-3 font-medium">Class</th>
              <th className="py-2 px-2 font-medium text-right">Support</th>
              <th className="py-2 px-2 font-medium text-right">Predicted</th>
              <th className="py-2 px-2 font-medium text-right">Precision</th>
              <th className="py-2 px-2 font-medium text-right">Recall</th>
              <th className="py-2 pl-2 font-medium text-right">F1</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule font-mono tabular-nums">
            {labels.map((label, idx) => {
              const tp = counts[idx][idx];
              const predTot = colTotals[idx];
              const sup = rowTotals[idx];
              const prec = predTot > 0 ? tp / predTot : 0;
              const rec = sup > 0 ? tp / sup : 0;
              const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
              return (
                <tr key={label}>
                  <td className="py-2 pr-3 font-sans text-ink">{DISPLAY_LABEL[label]}</td>
                  <td className="py-2 px-2 text-right text-ink-secondary">{sup.toLocaleString()}</td>
                  <td className="py-2 px-2 text-right text-ink-secondary">{predTot.toLocaleString()}</td>
                  <td className="py-2 px-2 text-right text-ink">{prec.toFixed(4)}</td>
                  <td className="py-2 px-2 text-right text-ink">{rec.toFixed(4)}</td>
                  <td className="py-2 pl-2 text-right text-ink font-medium">{f1.toFixed(4)}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      <p className="mt-4 pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed">
        The predicted Draw column is identically zero because draws represent only 4.3% of training games (4.9% in test). Across the entire held-out test set, the highest predicted draw probability is 4.8% (peaking at rating difference −85)—never exceeding either win class under argmax classification. Even in a separate threshold diagnostic (not used as the primary model), flagging draws at <span className="font-mono">p_draw ≥ 0.044–0.0475</span> yields draw precision ≤ 5.9% (F1 ≤ 0.101), confirming that signed rating difference alone carries very weak signal for separating draws from decisive games.
      </p>
    </div>
  );
}
