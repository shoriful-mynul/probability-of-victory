import { ArrowRight } from 'lucide-react';
import { formatPct, formatPValue, formatSigned } from '../types/analysis';
import { ExploratoryData, PairedBootstrapMetric } from '../types/exploratory';

interface MethodologyFlowProps {
  rawRows: number;
  analyzedGames: number;
  trainN: number;
  testN: number;
}

export function MethodologyFlow({
  rawRows,
  analyzedGames,
  trainN,
  testN,
}: MethodologyFlowProps) {
  const steps = [
    {
      index: '01',
      title: 'Dataset',
      stat: `${rawRows.toLocaleString()} rows`,
      detail: 'Kaggle Lichess CSV (16 columns, CC0)',
    },
    {
      index: '02',
      title: 'Integrity audit',
      stat: `${analyzedGames.toLocaleString()} rated`,
      detail: 'Deduplicate, drop unrated & self-play',
    },
    {
      index: '03',
      title: 'Features',
      stat: 'White − Black',
      detail: 'Pre-game signed rating difference',
    },
    {
      index: '04',
      title: 'Temporal split',
      stat: `${trainN.toLocaleString()} / ${testN.toLocaleString()}`,
      detail: 'Chronological 80/20 (no split ties)',
    },
    {
      index: '05',
      title: 'Logit MLE',
      stat: '3 classes',
      detail: 'Damped Newton-Raphson (seed 42)',
    },
    {
      index: '06',
      title: 'Evaluation',
      stat: 'Held-out test',
      detail: 'Log loss, Brier, ECE & bootstrap CIs',
    },
  ];

  return (
    <div className="mb-10 bg-white border border-rule p-5 sm:p-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-rule pb-3 mb-5">
        <h3 className="font-serif text-base font-medium text-ink">
          End-to-End Research Pipeline
        </h3>
        <span className="font-mono text-xs text-ink-muted tabular-nums">
          Primary experiment flow (Python stdlib-only)
        </span>
      </div>

      <ol className="grid sm:grid-cols-2 lg:grid-cols-6 gap-4">
        {steps.map((step, idx) => (
          <li
            key={step.index}
            className="relative flex flex-col justify-between border border-rule bg-paper/60 p-3.5"
          >
            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-[11px] text-ink-muted tabular-nums">
                  {step.index}
                </span>
                {idx < steps.length - 1 && (
                  <ArrowRight
                    className="hidden lg:block w-3.5 h-3.5 text-ink-muted/70 shrink-0"
                    aria-hidden="true"
                  />
                )}
              </div>
              <div className="mt-1.5 font-serif text-sm font-medium text-ink">
                {step.title}
              </div>
              <div className="mt-1 font-mono text-xs font-medium text-lapis tabular-nums">
                {step.stat}
              </div>
            </div>
            <p className="mt-2 text-[11px] text-ink-secondary leading-snug">
              {step.detail}
            </p>
          </li>
        ))}
      </ol>
    </div>
  );
}

const METRIC_LABELS: Record<string, string> = {
  accuracy: 'Accuracy',
  multiclass_log_loss_nat: 'Multiclass log loss (nats)',
  mean_neg_log10_likelihood: 'Mean neg. log₁₀ likelihood',
  test_mcfadden_pseudo_r2: 'Test McFadden R²',
  multiclass_brier_score: 'Multiclass Brier score',
  white_score_brier_score: 'White-score Brier score',
  macro_f1: 'Macro F1',
  weighted_f1: 'Weighted F1',
  balanced_accuracy: 'Balanced accuracy',
  decile_ece_white_score: 'Decile ECE (White score)',
  decile_mace_white_score: 'Decile MACE (White score)',
};

function PairedForestPlot({ paired }: { paired: Record<string, PairedBootstrapMetric> }) {
  const keys = [
    'accuracy',
    'multiclass_log_loss_nat',
    'multiclass_brier_score',
    'white_score_brier_score',
    'macro_f1',
    'weighted_f1',
    'balanced_accuracy',
  ];

  // Normalize each interval to [-0.008, +0.008] for clean visual comparability around zero
  // Wait: scales differ slightly (white_score_brier is 0.00017 vs accuracy -0.00647), so plot
  // each row on its own symmetric local scale centered at 0 with exact min/max tick labels.
  return (
    <div className="bg-white border border-rule p-5 sm:p-6">
      <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-rule pb-3 mb-4">
        <div>
          <h3 className="font-serif text-base font-medium text-ink">
            Paired Bootstrap 95% CIs (Secondary − Primary)
          </h3>
          <p className="text-xs text-ink-muted mt-0.5">
            Symmetric local scale centered at 0 · All 7 intervals span zero
          </p>
        </div>
        <span className="font-mono text-xs text-ink-muted tabular-nums">
          B = 2,000 paired resamples
        </span>
      </div>

      <div className="space-y-3.5">
        {keys.map((key) => {
          const item = paired[key];
          if (!item) return null;
          const maxAbs = Math.max(Math.abs(item.ci95_low), Math.abs(item.ci95_high)) * 1.25 || 0.001;
          const toPct = (v: number) => 50 + (v / maxAbs) * 44;
          const xLow = toPct(item.ci95_low);
          const xHigh = toPct(item.ci95_high);
          const xPt = toPct(item.diff_secondary_minus_primary);
          const betterText =
            item.direction_convention === 'higher_is_better' ? 'higher better' : 'lower better';
          const favText =
            item.direction_convention === 'higher_is_better'
              ? 'Secondary better →'
              : '← Secondary better';

          return (
            <div key={key} className="grid sm:grid-cols-[200px_1fr_155px] gap-2 sm:gap-4 items-center text-xs">
              <div>
                <div className="font-medium text-ink">{METRIC_LABELS[key] ?? key}</div>
                <div className="text-[11px] text-ink-muted">
                  {betterText} · {favText}
                </div>
              </div>

              <div className="relative h-7 flex items-center" aria-hidden="true">
                <svg viewBox="0 0 100 20" preserveAspectRatio="none" className="w-full h-5 overflow-visible">
                  {/* Track */}
                  <line x1="6" y1="10" x2="94" y2="10" stroke="#e0dad0" strokeWidth="1" vectorEffect="non-scaling-stroke" />
                  {/* Zero vertical reference */}
                  <line x1="50" y1="2" x2="50" y2="18" stroke="#1c1917" strokeWidth="1.2" strokeDasharray="2 2" vectorEffect="non-scaling-stroke" />
                  {/* 95% CI segment */}
                  <line
                    x1={xLow}
                    y1="10"
                    x2={xHigh}
                    y2="10"
                    stroke="#8a5a1e"
                    strokeWidth="2.5"
                    vectorEffect="non-scaling-stroke"
                  />
                  {/* End caps */}
                  <line x1={xLow} y1="6.5" x2={xLow} y2="13.5" stroke="#8a5a1e" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
                  <line x1={xHigh} y1="6.5" x2={xHigh} y2="13.5" stroke="#8a5a1e" strokeWidth="1.5" vectorEffect="non-scaling-stroke" />
                </svg>
                <div
                  className="absolute w-2.5 h-2.5 rounded-full bg-lapis border border-white -translate-x-1/2"
                  style={{ left: `${xPt}%` }}
                />
              </div>

              <div className="font-mono text-[11px] sm:text-right text-ink tabular-nums">
                <div className="font-medium">
                  {formatSigned(item.diff_secondary_minus_primary, 5)}
                </div>
                <div className="text-ink-muted">
                  [{formatSigned(item.ci95_low, 5)}, {formatSigned(item.ci95_high, 5)}]
                </div>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

function MiniConfusionMatrix({
  title,
  subtitle,
  counts,
  labels,
}: {
  title: string;
  subtitle: string;
  counts: number[][];
  labels: ('white' | 'draw' | 'black')[];
}) {
  const shortLabel: Record<'white' | 'draw' | 'black', string> = {
    white: 'White',
    draw: 'Draw',
    black: 'Black',
  };
  return (
    <div className="bg-white border border-rule p-5">
      <h4 className="font-serif text-sm font-medium text-ink">{title}</h4>
      <p className="text-xs text-ink-muted mt-0.5 mb-3">{subtitle}</p>
      <table className="w-full border-collapse text-xs font-mono tabular-nums">
        <thead>
          <tr className="text-ink-muted border-b border-rule">
            <th className="py-1.5 pr-2 text-left font-sans font-normal">Actual \ Pred</th>
            {labels.map((c) => (
              <th key={c} className="py-1.5 px-1.5 text-center font-sans font-medium">
                {shortLabel[c]}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-rule">
          {labels.map((r, rIdx) => (
            <tr key={r}>
              <th className="py-2 pr-2 text-left font-sans font-medium text-ink">
                {shortLabel[r]}
              </th>
              {labels.map((c, cIdx) => {
                const v = counts[rIdx][cIdx];
                const isDiag = rIdx === cIdx;
                return (
                  <td
                    key={c}
                    className={`py-2 px-1.5 text-center border border-rule/60 ${
                      v === 0
                        ? 'text-ink-muted bg-paper/60'
                        : isDiag
                          ? 'text-lapis font-medium bg-[#eef2fa]'
                          : 'text-ink-secondary bg-white'
                    }`}
                  >
                    {v.toLocaleString()}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function SecondaryComparisonSection({ data }: { data: ExploratoryData }) {
  const fit = data.secondary_training_fit;
  const raw100 = data.secondary_parameters_raw_per_100;
  const std = data.secondary_config.standardization_train_only;
  const pTest = data.primary_test_evaluation_check;
  const sTest = data.secondary_test_evaluation;
  const llDiff = data.paired_test_log_loss_diff;

  const displayMetrics = [
    'accuracy',
    'multiclass_log_loss_nat',
    'multiclass_brier_score',
    'white_score_brier_score',
    'macro_f1',
    'weighted_f1',
    'balanced_accuracy',
    'decile_ece_white_score',
  ];
  const filteredRows = data.paired_table.filter((r) => displayMetrics.includes(r.metric));

  return (
    <div className="space-y-8">
      {/* Framing note */}
      <div className="grid lg:grid-cols-12 gap-6 bg-white border border-rule p-5 sm:p-6">
        <div className="lg:col-span-7">
          <div className="text-xs font-mono text-bronze mb-1">
            Exploratory extension · Does not replace primary model
          </div>
          <h3 className="font-serif text-lg font-medium text-ink">
            Hypothesis: Does Average Player Rating Add Predictive Information?
          </h3>
          <p className="mt-2 text-sm text-ink-secondary leading-relaxed">
            Using the exact frozen <code className="font-mono text-xs">baseline_v1</code> train/test
            split IDs ({data.secondary_config.train_n.toLocaleString()} train /{' '}
            {data.secondary_config.test_n.toLocaleString()} test, zero missing features) and
            training-only z-score standardization (rating diff mean {std.rating_diff_mean.toFixed(2)},
            SD {std.rating_diff_std.toFixed(2)}; average rating mean{' '}
            {std.average_rating_mean.toFixed(2)}, SD {std.average_rating_std.toFixed(2)}; Pearson r ={' '}
            {std.pearson_r_train.toFixed(4)}), we add{' '}
            <code className="font-mono text-xs">(white_rating + black_rating) / 2</code> alongside
            rating difference.
          </p>
        </div>

        <dl className="lg:col-span-5 grid grid-cols-2 gap-4 border-t lg:border-t-0 lg:border-l border-rule pt-4 lg:pt-0 lg:pl-6 text-xs">
          <div>
            <dt className="text-ink-muted">In-sample nested LR test</dt>
            <dd className="mt-1 font-mono text-lg font-medium text-ink tabular-nums">
              χ² = {fit.nested_lr_chi2_vs_primary.toFixed(2)}
            </dd>
            <dd className="text-ink-secondary tabular-nums">
              df = {fit.nested_lr_df}, p = {formatPValue(fit.nested_lr_p_value)}
            </dd>
          </div>
          <div>
            <dt className="text-ink-muted">Draw slope (+100 avg pts)</dt>
            <dd className="mt-1 font-mono text-lg font-medium text-bronze tabular-nums">
              +{raw100.draw_slope_avg_per_100.estimate.toFixed(4)}
            </dd>
            <dd className="text-ink-secondary tabular-nums">
              OR {raw100.draw_slope_avg_per_100.odds_ratio_per_100.toFixed(3)}×, p ={' '}
              {formatPValue(raw100.draw_slope_avg_per_100.p_value)}
            </dd>
          </div>
          <div>
            <dt className="text-ink-muted">White slope (+100 avg pts)</dt>
            <dd className="mt-1 font-mono text-base font-medium text-ink tabular-nums">
              {formatSigned(raw100.white_slope_avg_per_100.estimate, 4)}
            </dd>
            <dd className="text-ink-secondary tabular-nums">
              p = {formatPValue(raw100.white_slope_avg_per_100.p_value)} (null-like)
            </dd>
          </div>
          <div>
            <dt className="text-ink-muted">Test log-loss diff (S − P)</dt>
            <dd className="mt-1 font-mono text-base font-medium text-ink tabular-nums">
              {formatSigned(llDiff.mean_secondary_minus_primary, 5)}
            </dd>
            <dd className="text-ink-secondary tabular-nums">
              SE {llDiff.se.toFixed(5)}, p = {llDiff.two_sided_p_value.toFixed(3)}
            </dd>
          </div>
        </dl>
      </div>

      {/* Side-by-side comparison table */}
      <div className="bg-white border border-rule p-5 sm:p-6 overflow-x-auto">
        <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
          <h3 className="font-serif text-base font-medium text-ink">
            Primary vs. Secondary Out-of-Sample Test Metrics
          </h3>
          <span className="font-mono text-xs text-ink-muted tabular-nums">
            Δ = Secondary − Primary · Held-out n = {sTest.metrics.n_test.toLocaleString()}
          </span>
        </div>

        <table className="w-full text-xs border-collapse min-w-[580px]">
          <thead>
            <tr className="border-y border-rule text-ink-muted text-left">
              <th className="py-2.5 pr-4 font-medium">Metric</th>
              <th className="py-2.5 px-3 font-medium text-right">Primary (diff)</th>
              <th className="py-2.5 px-3 font-medium text-right">Secondary (+avg)</th>
              <th className="py-2.5 px-3 font-medium text-right">Δ (S − P)</th>
              <th className="py-2.5 pl-3 font-medium">Direction / Reading</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule font-mono tabular-nums">
            {filteredRows.map((row) => (
              <tr key={row.metric}>
                <td className="py-2.5 pr-4 font-sans text-ink">
                  {METRIC_LABELS[row.metric] ?? row.metric}
                </td>
                <td className="py-2.5 px-3 text-right text-ink">
                  {row.primary.toFixed(5)}
                </td>
                <td className="py-2.5 px-3 text-right text-ink-secondary">
                  {row.secondary.toFixed(5)}
                </td>
                <td className="py-2.5 px-3 text-right font-medium text-ink">
                  {formatSigned(row.diff_secondary_minus_primary, 5)}
                </td>
                <td className="py-2.5 pl-3 font-sans text-ink-secondary">
                  {row.direction_convention === 'higher_is_better' ? 'Higher better' : 'Lower better'} ·{' '}
                  point favors {row.better_model}
                </td>
              </tr>
            ))}
            <tr>
              <td className="py-2.5 pr-4 font-sans text-ink">Draw predictions (argmax)</td>
              <td className="py-2.5 px-3 text-right text-bronze">0</td>
              <td className="py-2.5 px-3 text-right text-bronze">0</td>
              <td className="py-2.5 px-3 text-right text-ink-muted">0</td>
              <td className="py-2.5 pl-3 font-sans text-ink-secondary">
                Secondary max p_draw = {formatPct(sTest.metrics.p_draw_max, 2)} (vs{' '}
                {formatPct(pTest.metrics.p_draw_max, 2)} primary)
              </td>
            </tr>
          </tbody>
        </table>

        <p className="mt-4 pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed">
          <strong>Key takeaway:</strong> Adding average rating captures the higher empirical draw
          rate among stronger players inside training (likelihood-ratio χ² ={' '}
          {fit.nested_lr_chi2_vs_primary.toFixed(2)}, p = {formatPValue(fit.nested_lr_p_value)}),
          lifting the maximum predicted draw probability from{' '}
          {formatPct(pTest.metrics.p_draw_max, 2)} to {formatPct(sTest.metrics.p_draw_max, 2)}.
          However, it still produces <strong>zero draw predictions</strong> under argmax, and on the
          held-out test set every paired bootstrap 95% CI includes zero—so there is{' '}
          <strong>no reliable evidence of out-of-sample improvement</strong> over the simpler
          primary model. Note also that training standard errors assume independent games.
        </p>
      </div>

      {/* Side-by-side confusion matrices */}
      <div className="grid md:grid-cols-2 gap-6">
        <MiniConfusionMatrix
          title="Primary Model Confusion Matrix"
          subtitle={`Acc. ${formatPct(
            pTest.confusion_matrix.counts.reduce((s, row, i) => s + row[i], 0) /
              pTest.confusion_matrix.counts.reduce((s, row) => s + row.reduce((a, b) => a + b, 0), 0),
            2
          )} · Macro F1 ${pTest.metrics.macro_f1.toFixed(4)} · Draw recall 0.0%`}
          counts={pTest.confusion_matrix.counts}
          labels={pTest.confusion_matrix.labels}
        />
        <MiniConfusionMatrix
          title="Secondary Model Confusion Matrix"
          subtitle={`Acc. ${formatPct(
            sTest.confusion_matrix.counts.reduce((s, row, i) => s + row[i], 0) /
              sTest.confusion_matrix.counts.reduce((s, row) => s + row.reduce((a, b) => a + b, 0), 0),
            2
          )} · Macro F1 ${sTest.metrics.macro_f1.toFixed(4)} · Draw recall 0.0%`}
          counts={sTest.confusion_matrix.counts}
          labels={sTest.confusion_matrix.labels}
        />
      </div>

      {/* Paired bootstrap forest plot */}
      <PairedForestPlot paired={data.bootstrap.paired_bootstrap} />
    </div>
  );
}

export function StatisticalUncertaintySection({ data }: { data: ExploratoryData }) {
  const b = data.bootstrap;
  const overallKeys = [
    'accuracy',
    'multiclass_log_loss_nat',
    'multiclass_brier_score',
    'white_score_brier_score',
    'macro_f1',
    'weighted_f1',
    'balanced_accuracy',
  ];

  const classes: ('white' | 'draw' | 'black')[] = ['white', 'draw', 'black'];
  const classLabels: Record<'white' | 'draw' | 'black', string> = {
    white: 'White win',
    draw: 'Draw',
    black: 'Black win',
  };

  const fmtCI = (low: number | null, high: number | null) =>
    low === null || high === null ? 'Undefined (0/0)' : `[${low.toFixed(5)}, ${high.toFixed(5)}]`;

  return (
    <div className="space-y-8">
      {/* Primary bootstrap CI table */}
      <div className="bg-white border border-rule p-5 sm:p-6 overflow-x-auto">
        <div className="flex flex-wrap items-baseline justify-between gap-2 border-b border-rule pb-3 mb-4">
          <div>
            <h3 className="font-serif text-base font-medium text-ink">
              Primary Model 95% Percentile Bootstrap Intervals
            </h3>
            <p className="text-xs text-ink-muted mt-0.5 tabular-nums">
              Test set n = {b.test_n.toLocaleString()} · B = {b.replicates.toLocaleString()} resamples
              with replacement · Fixed seed = {b.random_seed}
            </p>
          </div>
        </div>

        <table className="w-full text-xs border-collapse min-w-[560px]">
          <thead>
            <tr className="border-y border-rule text-ink-muted text-left">
              <th className="py-2.5 pr-4 font-medium">Metric</th>
              <th className="py-2.5 px-3 font-medium text-right">Point estimate</th>
              <th className="py-2.5 px-3 font-medium text-right">Bootstrap SD</th>
              <th className="py-2.5 px-3 font-medium text-right">95% percentile CI</th>
              <th className="py-2.5 pl-3 font-medium text-right">Visual span</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule font-mono tabular-nums">
            {overallKeys.map((key) => {
              const s = b.primary_overall[key];
              if (!s || s.point_estimate === null || s.ci95_low === null || s.ci95_high === null) {
                return null;
              }
              const pad = (s.ci95_high - s.ci95_low) * 0.35;
              const loBound = s.ci95_low - pad;
              const hiBound = s.ci95_high + pad;
              const span = hiBound - loBound || 1;
              const xLow = ((s.ci95_low - loBound) / span) * 100;
              const xHigh = ((s.ci95_high - loBound) / span) * 100;
              const xPt = ((s.point_estimate - loBound) / span) * 100;

              return (
                <tr key={key}>
                  <td className="py-3 pr-4 font-sans text-ink">
                    {METRIC_LABELS[key] ?? key}
                  </td>
                  <td className="py-3 px-3 text-right font-medium text-ink">
                    {s.point_estimate.toFixed(5)}
                  </td>
                  <td className="py-3 px-3 text-right text-ink-secondary">
                    {s.std?.toFixed(5)}
                  </td>
                  <td className="py-3 px-3 text-right text-ink whitespace-nowrap">
                    [{s.ci95_low.toFixed(5)}, {s.ci95_high.toFixed(5)}]
                  </td>
                  <td className="py-3 pl-3 w-36">
                    <div className="relative h-4 flex items-center" aria-hidden="true">
                      <div className="w-full h-px bg-rule" />
                      <div
                        className="absolute h-1 bg-bronze/75"
                        style={{ left: `${xLow}%`, width: `${Math.max(2, xHigh - xLow)}%` }}
                      />
                      <div
                        className="absolute w-2 h-2 rounded-full bg-lapis -translate-x-1/2"
                        style={{ left: `${xPt}%` }}
                      />
                    </div>
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Per-class bootstrap CIs + zero-denominator disclosure */}
      <div className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white border border-rule p-5 sm:p-6 overflow-x-auto">
          <h3 className="font-serif text-base font-medium text-ink mb-1">
            Per-Class 95% Bootstrap Intervals (Primary Model)
          </h3>
          <p className="text-xs text-ink-muted mb-4">
            Zero-denominator cases are tracked explicitly rather than discarded.
          </p>
          <table className="w-full text-xs border-collapse min-w-[440px]">
            <thead>
              <tr className="border-y border-rule text-ink-muted text-left">
                <th className="py-2 pr-3 font-medium">Class</th>
                <th className="py-2 px-2 font-medium">Metric</th>
                <th className="py-2 px-2 font-medium text-right">Point</th>
                <th className="py-2 px-2 font-medium text-right">95% CI</th>
                <th className="py-2 pl-2 font-medium text-right">Defined</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-rule font-mono tabular-nums">
              {classes.flatMap((cls) =>
                (['precision', 'recall', 'f1'] as const).map((metricName, mIdx) => {
                  const s = b.primary_per_class[cls][metricName];
                  return (
                    <tr key={`${cls}-${metricName}`}>
                      <td className="py-2 pr-3 font-sans text-ink">
                        {mIdx === 0 ? classLabels[cls] : ''}
                      </td>
                      <td className="py-2 px-2 font-sans text-ink-secondary capitalize">
                        {metricName}
                      </td>
                      <td className="py-2 px-2 text-right text-ink">
                        {s.point_estimate === null ? '—' : s.point_estimate.toFixed(5)}
                      </td>
                      <td className="py-2 px-2 text-right text-ink-secondary whitespace-nowrap">
                        {fmtCI(s.ci95_low, s.ci95_high)}
                      </td>
                      <td className="py-2 pl-2 text-right text-ink-muted">
                        {s.defined_count.toLocaleString()}/{b.replicates.toLocaleString()}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        <div className="lg:col-span-5 bg-white border border-rule p-5 sm:p-6 flex flex-col justify-between gap-4">
          <div>
            <h3 className="font-serif text-base font-medium text-ink">
              What These Intervals Do — and Do Not — Capture
            </h3>
            <ul className="mt-3 space-y-2.5 text-xs text-ink-secondary leading-relaxed list-disc pl-4">
              {b.uncertainty_caveats.map((caveat) => (
                <li key={caveat}>{caveat}</li>
              ))}
            </ul>
          </div>

          <div className="pt-4 border-t border-rule">
            <h4 className="font-serif text-sm font-medium text-ink">
              Zero-Denominator Convention
            </h4>
            <p className="mt-1.5 text-xs text-ink-secondary leading-relaxed">
              {b.zero_denominator_convention}
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
