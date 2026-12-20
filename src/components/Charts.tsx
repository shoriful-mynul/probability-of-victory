import { useState } from 'react';
import {
  CalibrationDecileBin,
  CalibrationFixedBin,
  HistogramBin,
  ProbabilityCurvePoint,
  RatingBandCalibration,
  formatPct,
  formatSigned,
} from '../types/analysis';

/* -------------------------------------------------------------------------- */
/* 1. Three-Outcome Probability Curve + Empirical Rating-Band Overlay         */
/* -------------------------------------------------------------------------- */

interface ProbabilityCurveChartProps {
  curve: ProbabilityCurvePoint[];
  bands: RatingBandCalibration[];
}

export function ProbabilityCurveChart({ curve, bands }: ProbabilityCurveChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 720;
  const h = 360;
  const pad = { top: 24, right: 24, bottom: 50, left: 54 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const xMin = -600;
  const xMax = 600;
  const xScale = (d: number) => pad.left + ((Math.max(xMin, Math.min(xMax, d)) - xMin) / (xMax - xMin)) * innerW;
  const yScale = (p: number) => pad.top + (1 - p) * innerH;

  const filteredCurve = curve.filter((pt) => pt.rating_diff >= xMin && pt.rating_diff <= xMax);

  const makePath = (getter: (pt: ProbabilityCurvePoint) => number) =>
    filteredCurve
      .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xScale(pt.rating_diff).toFixed(1)} ${yScale(getter(pt)).toFixed(1)}`)
      .join(' ');

  const xTicks = [-600, -400, -200, 0, 200, 400, 600];
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0];

  const hoveredBand = hoverIdx !== null ? bands[hoverIdx] : null;

  return (
    <div className="bg-white border border-rule p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-ink-secondary">
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-lapis inline-block" aria-hidden="true" />
            White win (model &amp; test bands)
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-slate-deep inline-block" aria-hidden="true" />
            Black win (model &amp; test bands)
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-4 h-0.5 bg-bronze inline-block" aria-hidden="true" />
            Draw (model &amp; test bands)
          </span>
        </div>
        <span className="font-mono text-xs text-ink-muted">
          Hover markers to inspect test bands
        </span>
      </div>

      <div className="relative w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${w} ${h}`}
          className="w-full h-auto min-w-[480px] block"
          role="img"
          aria-label="Fitted multinomial logistic regression outcome probabilities versus held-out test set empirical rates across rating difference bands"
        >
          {/* Horizontal gridlines */}
          {yTicks.map((t) => (
            <g key={t}>
              <line
                x1={pad.left}
                x2={w - pad.right}
                y1={yScale(t)}
                y2={yScale(t)}
                stroke={t === 0.5 ? '#c7bfb2' : '#ece7df'}
                strokeDasharray={t === 0.5 ? '4 4' : undefined}
                strokeWidth="1"
              />
              <text
                x={pad.left - 10}
                y={yScale(t) + 4}
                textAnchor="end"
                className="fill-[#68625c] font-mono text-[11px]"
              >
                {`${Math.round(t * 100)}%`}
              </text>
            </g>
          ))}

          {/* Vertical zero reference */}
          <line
            x1={xScale(0)}
            x2={xScale(0)}
            y1={pad.top}
            y2={h - pad.bottom}
            stroke="#c7bfb2"
            strokeDasharray="4 4"
            strokeWidth="1"
          />

          {/* X-axis ticks */}
          {xTicks.map((t) => (
            <g key={t}>
              <line
                x1={xScale(t)}
                x2={xScale(t)}
                y1={h - pad.bottom}
                y2={h - pad.bottom + 5}
                stroke="#a8a095"
              />
              <text
                x={xScale(t)}
                y={h - pad.bottom + 20}
                textAnchor="middle"
                className="fill-[#68625c] font-mono text-[11px]"
              >
                {t > 0 ? `+${t}` : t}
              </text>
            </g>
          ))}

          <text
            x={pad.left + innerW / 2}
            y={h - 10}
            textAnchor="middle"
            className="fill-[#44403c] font-sans text-[12px]"
          >
            Rating difference (White rating − Black rating)
          </text>

          {/* Fitted model lines */}
          <path d={makePath((p) => p.p_white)} fill="none" stroke="#1e3a8a" strokeWidth="2.4" />
          <path d={makePath((p) => p.p_black)} fill="none" stroke="#334155" strokeWidth="2.2" />
          <path d={makePath((p) => p.p_draw)} fill="none" stroke="#8a5a1e" strokeWidth="2" />

          {/* Empirical test-band markers */}
          {bands.map((b, idx) => {
            const cx = xScale(b.mean_diff);
            const active = hoverIdx === idx;
            return (
              <g
                key={b.band}
                onMouseEnter={() => setHoverIdx(idx)}
                onMouseLeave={() => setHoverIdx(null)}
                onClick={() => setHoverIdx(active ? null : idx)}
                className="cursor-pointer"
              >
                {active && (
                  <line
                    x1={cx}
                    x2={cx}
                    y1={pad.top}
                    y2={h - pad.bottom}
                    stroke="#1e3a8a"
                    strokeOpacity="0.25"
                    strokeWidth="1"
                  />
                )}
                <circle
                  cx={cx}
                  cy={yScale(b.actual_white_rate)}
                  r={active ? 5.5 : 4}
                  fill="#ffffff"
                  stroke="#1e3a8a"
                  strokeWidth="2"
                />
                <circle
                  cx={cx}
                  cy={yScale(b.actual_black_rate)}
                  r={active ? 5.5 : 4}
                  fill="#ffffff"
                  stroke="#334155"
                  strokeWidth="2"
                />
                <circle
                  cx={cx}
                  cy={yScale(b.actual_draw_rate)}
                  r={active ? 5 : 3.5}
                  fill="#ffffff"
                  stroke="#8a5a1e"
                  strokeWidth="2"
                />
                {/* Invisible wider hit target */}
                <rect
                  x={cx - 14}
                  y={pad.top}
                  width={28}
                  height={innerH}
                  fill="transparent"
                />
              </g>
            );
          })}
        </svg>
      </div>

      {/* Live readout strip */}
      <div className="mt-4 pt-3 border-t border-rule min-h-[44px] flex flex-wrap items-center justify-between gap-3 text-xs">
        {hoveredBand ? (
          <>
            <span className="font-mono text-ink tabular-nums">
              Band {hoveredBand.band} · n = {hoveredBand.n} · mean Δ = {hoveredBand.mean_diff > 0 ? `+${hoveredBand.mean_diff}` : hoveredBand.mean_diff}
            </span>
            <span className="font-mono text-ink-secondary tabular-nums">
              Actual: W {formatPct(hoveredBand.actual_white_rate)} / D {formatPct(hoveredBand.actual_draw_rate)} / B {formatPct(hoveredBand.actual_black_rate)}
              {' · '}
              Pred: W {formatPct(hoveredBand.pred_white_rate)} / D {formatPct(hoveredBand.pred_draw_rate)} / B {formatPct(hoveredBand.pred_black_rate)}
            </span>
          </>
        ) : (
          <span className="text-ink-muted">
            Solid lines show the training-fitted multinomial logistic regression curves; hollow circles show held-out test set observed rates across 11 rating-difference bands.
          </span>
        )}
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 2. Expected White-Score Calibration Plot + Residual Strip                  */
/* -------------------------------------------------------------------------- */

interface CalibrationChartProps {
  bins: (CalibrationDecileBin | CalibrationFixedBin)[];
  mode: 'decile' | 'fixed';
}

export function CalibrationChart({ bins, mode }: CalibrationChartProps) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const w = 640;
  const h = 380;
  const pad = { top: 24, right: 28, bottom: 52, left: 56 };
  const innerW = w - pad.left - pad.right;
  const innerH = h - pad.top - pad.bottom;

  const scaleX = (v: number) => pad.left + v * innerW;
  const scaleY = (v: number) => pad.top + (1 - v) * innerH;
  const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0];

  const activeBin = hoverIdx !== null ? bins[hoverIdx] : null;
  const maxAbsGap = Math.max(0.08, ...bins.map((b) => Math.abs(b.residual_actual_minus_pred)));

  return (
    <div className="bg-white border border-rule p-5 sm:p-6">
      <div className="flex flex-wrap items-center justify-between gap-3 mb-4 text-xs text-ink-secondary">
        <div className="flex items-center gap-5">
          <span className="inline-flex items-center gap-2">
            <span className="w-4 border-t border-dashed border-[#8c8478] inline-block" aria-hidden="true" />
            Perfect calibration (y = x)
          </span>
          <span className="inline-flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-lapis inline-block" aria-hidden="true" />
            Observed mean (±95% CI)
          </span>
        </div>
        <span className="font-mono text-ink-muted">
          {mode === 'decile' ? '10 equal-frequency bins' : '10 fixed 0.10-width bins'}
        </span>
      </div>

      <div className="w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${w} ${h}`}
          className="w-full h-auto min-w-[440px] block"
          role="img"
          aria-label="Calibration plot comparing mean predicted White expected score with mean actual White score on the held-out test set"
        >
          {/* Gridlines */}
          {ticks.map((t) => (
            <g key={t}>
              <line x1={pad.left} x2={w - pad.right} y1={scaleY(t)} y2={scaleY(t)} stroke="#ece7df" strokeWidth="1" />
              <line x1={scaleX(t)} x2={scaleX(t)} y1={pad.top} y2={h - pad.bottom} stroke="#ece7df" strokeWidth="1" />
              <text x={pad.left - 10} y={scaleY(t) + 4} textAnchor="end" className="fill-[#68625c] font-mono text-[11px]">
                {t.toFixed(1)}
              </text>
              <text x={scaleX(t)} y={h - pad.bottom + 20} textAnchor="middle" className="fill-[#68625c] font-mono text-[11px]">
                {t.toFixed(1)}
              </text>
            </g>
          ))}

          {/* Axis labels */}
          <text x={pad.left + innerW / 2} y={h - 12} textAnchor="middle" className="fill-[#44403c] font-sans text-[12px]">
            Mean predicted White expected score
          </text>
          <text
            x={16}
            y={pad.top + innerH / 2}
            textAnchor="middle"
            transform={`rotate(-90 16 ${pad.top + innerH / 2})`}
            className="fill-[#44403c] font-sans text-[12px]"
          >
            Mean actual White score
          </text>

          {/* Identity diagonal */}
          <line
            x1={scaleX(0)}
            y1={scaleY(0)}
            x2={scaleX(1)}
            y2={scaleY(1)}
            stroke="#8c8478"
            strokeDasharray="5 5"
            strokeWidth="1.25"
          />

          {/* Connecting line through observed means */}
          <path
            d={bins
              .map((b, i) => `${i === 0 ? 'M' : 'L'} ${scaleX(b.mean_predicted_score).toFixed(1)} ${scaleY(b.mean_actual_score).toFixed(1)}`)
              .join(' ')}
            fill="none"
            stroke="#1e3a8a"
            strokeWidth="1.75"
            strokeOpacity="0.65"
          />

          {/* Error bars and dots */}
          {bins.map((b, idx) => {
            const cx = scaleX(b.mean_predicted_score);
            const cy = scaleY(b.mean_actual_score);
            const lo = scaleY(b.actual_ci95_low);
            const hi = scaleY(b.actual_ci95_high);
            const active = hoverIdx === idx;
            return (
              <g
                key={idx}
                onMouseEnter={() => setHoverIdx(idx)}
                onMouseLeave={() => setHoverIdx(null)}
                onClick={() => setHoverIdx(active ? null : idx)}
                className="cursor-pointer"
              >
                <line x1={cx} x2={cx} y1={lo} y2={hi} stroke="#1e3a8a" strokeOpacity={active ? 0.95 : 0.45} strokeWidth={active ? 2.2 : 1.4} />
                <line x1={cx - 4} x2={cx + 4} y1={lo} y2={lo} stroke="#1e3a8a" strokeOpacity={active ? 0.95 : 0.45} strokeWidth="1.2" />
                <line x1={cx - 4} x2={cx + 4} y1={hi} y2={hi} stroke="#1e3a8a" strokeOpacity={active ? 0.95 : 0.45} strokeWidth="1.2" />
                <circle
                  cx={cx}
                  cy={cy}
                  r={active ? 6.5 : 4.8}
                  fill="#1e3a8a"
                  stroke="#ffffff"
                  strokeWidth="1.75"
                />
                <circle cx={cx} cy={cy} r={14} fill="transparent" />
              </g>
            );
          })}
        </svg>
      </div>

      {/* Residual bar strip */}
      <div className="mt-5 pt-4 border-t border-rule">
        <div className="flex items-center justify-between text-xs text-ink-muted mb-2.5">
          <span>Residual per bin (Actual − Predicted)</span>
          <span className="font-mono tabular-nums">Range: ±{maxAbsGap.toFixed(2)}</span>
        </div>
        <div className="grid grid-cols-10 gap-1.5 items-center h-14">
          {bins.map((b, idx) => {
            const gap = b.residual_actual_minus_pred;
            const heightPct = Math.min(100, (Math.abs(gap) / maxAbsGap) * 100);
            const active = hoverIdx === idx;
            return (
              <div
                key={idx}
                onMouseEnter={() => setHoverIdx(idx)}
                onMouseLeave={() => setHoverIdx(null)}
                className="h-full flex flex-col justify-center relative cursor-pointer"
                title={`n=${b.n}, gap=${formatSigned(gap, 4)}`}
              >
                <div className="absolute inset-x-0 top-1/2 border-t border-rule" />
                <div className="h-1/2 flex items-end justify-center">
                  {gap > 0 && (
                    <div
                      className={`w-full max-w-[26px] transition-opacity ${active ? 'bg-lapis opacity-100' : 'bg-lapis opacity-75'}`}
                      style={{ height: `${heightPct}%` }}
                    />
                  )}
                </div>
                <div className="h-1/2 flex items-start justify-center">
                  {gap < 0 && (
                    <div
                      className={`w-full max-w-[26px] transition-opacity ${active ? 'bg-bronze opacity-100' : 'bg-bronze opacity-75'}`}
                      style={{ height: `${heightPct}%` }}
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
        <div className="mt-2 min-h-[20px] flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums">
          {activeBin ? (
            <span className="text-ink">
              {'bin_label' in activeBin ? `Bin ${activeBin.bin_label}` : `Decile ${activeBin.bin} (mean Δ ${activeBin.mean_rating_diff > 0 ? `+${activeBin.mean_rating_diff}` : activeBin.mean_rating_diff})`}
              {' · '}n = {activeBin.n} · Pred {activeBin.mean_predicted_score.toFixed(4)} · Actual {activeBin.mean_actual_score.toFixed(4)} · Gap {formatSigned(activeBin.residual_actual_minus_pred, 4)}
            </span>
          ) : (
            <span className="font-sans text-ink-muted">
              Blue bars above zero indicate White outperforming the model prediction; bronze bars below zero indicate underperformance.
            </span>
          )}
        </div>
      </div>
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* 3. Simple Accessible Bar Histogram (Rating Diff & Temporal Concentration)  */
/* -------------------------------------------------------------------------- */

interface BarChartProps {
  title: string;
  subtitle: string;
  items: { label: string; value: number }[];
  barColor?: string;
  highlightLabel?: string;
}

export function SimpleBarChart({
  title,
  subtitle,
  items,
  barColor = 'bg-slate-deep',
  highlightLabel,
}: BarChartProps) {
  const maxVal = Math.max(1, ...items.map((d) => d.value));

  return (
    <div className="bg-white border border-rule p-5 sm:p-6">
      <div className="border-b border-rule pb-3 mb-4">
        <h4 className="font-serif text-base font-medium text-ink">{title}</h4>
        <p className="text-xs text-ink-muted mt-0.5">{subtitle}</p>
      </div>
      <div className="space-y-2">
        {items.map((item) => {
          const pct = (item.value / maxVal) * 100;
          const isHighlight = highlightLabel === item.label;
          return (
            <div key={item.label} className="grid grid-cols-[88px_1fr_60px] items-center gap-3 text-xs">
              <span className="font-mono text-ink-secondary tabular-nums truncate">
                {item.label}
              </span>
              <div className="h-3.5 bg-paper w-full overflow-hidden">
                <div
                  className={`h-full ${isHighlight ? 'bg-lapis' : barColor}`}
                  style={{ width: `${Math.max(item.value > 0 ? 1.5 : 0, pct)}%` }}
                />
              </div>
              <span className="font-mono text-right text-ink tabular-nums">
                {item.value.toLocaleString()}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

export function RatingDiffHistogramChart({ bins }: { bins: HistogramBin[] }) {
  return (
    <SimpleBarChart
      title="Distribution of Rating Differences"
      subtitle="Analyzed rated games (n = 15,466), White rating minus Black rating"
      items={bins.map((b) => ({ label: b.label, value: b.count }))}
      barColor="bg-slate-deep"
      highlightLabel="0–99"
    />
  );
}
