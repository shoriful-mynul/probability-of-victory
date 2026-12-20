import { useState } from 'react';
import { ArrowDownToLine, ExternalLink } from 'lucide-react';
import rawAnalysis from './data/analysis.json';
import rawExploratory from './data/exploratory.json';
import {
  AnalysisData,
  formatPValue,
  formatPct,
  formatSigned,
} from './types/analysis';
import { ExploratoryData } from './types/exploratory';
import { ProbabilityExplorer } from './components/ProbabilityExplorer';
import {
  CalibrationChart,
  ProbabilityCurveChart,
  RatingDiffHistogramChart,
  SimpleBarChart,
} from './components/Charts';
import { ConfusionMatrix } from './components/ConfusionMatrix';
import {
  MethodologyFlow,
  SecondaryComparisonSection,
  StatisticalUncertaintySection,
} from './components/ExploratoryAndUncertainty';
import { InteractiveChessboard } from './components/InteractiveChessboard';

const data = rawAnalysis as unknown as AnalysisData;
const exploratory = rawExploratory as unknown as ExploratoryData;
const THUMBNAIL_SRC = '/src/assets/images/project_thumbnail_1797747272798.jpg';

function downloadFile(filename: string, content: string, mime: string) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function downloadMetricsCsv(analysis: AnalysisData) {
  const m = analysis.test_evaluation;
  const rows: [string, string | number][] = [
    ['n_test', m.n_test],
    ['accuracy', m.accuracy],
    ['majority_class_accuracy', m.majority_class_accuracy],
    ['decisive_accuracy', m.decisive_accuracy],
    ['log_loss_nat', m.log_loss_nat],
    ['null_log_loss_nat', m.null_log_loss_nat],
    ['mean_neg_log10_likelihood', m.mean_neg_log10_likelihood],
    ['test_mcfadden_pseudo_r2', m.test_mcfadden_pseudo_r2],
    ['multiclass_brier_score', m.multiclass_brier_score],
    ['white_score_brier_score', m.white_score_brier_score],
    ['expected_white_score_mean', m.expected_white_score_mean],
    ['actual_white_score_mean', m.actual_white_score_mean],
    ['decile_ece_white_score', m.decile_ece_white_score],
    ['decile_mace_white_score', m.decile_mace_white_score],
    ['fixed_width_ece_white_score', m.fixed_width_ece_white_score],
  ];
  const csv = ['metric,value', ...rows.map(([k, v]) => `${k},${v}`)].join('\n');
  downloadFile('probability-of-victory-metrics.csv', csv, 'text/csv;charset=utf-8');
}

function SectionHeading({
  number,
  title,
  subtitle,
}: {
  number: string;
  title: string;
  subtitle?: string;
}) {
  return (
    <div className="border-t border-ink/80 pt-5 mb-8">
      <div className="text-xs font-mono text-ink-muted tabular-nums mb-2">
        Section {number}
      </div>
      <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-ink [text-wrap:balance]">
        {title}
      </h2>
      {subtitle && (
        <p className="mt-2.5 text-[15px] text-ink-secondary max-w-2xl leading-relaxed">
          {subtitle}
        </p>
      )}
    </div>
  );
}

export default function App() {
  const [calMode, setCalMode] = useState<'decile' | 'fixed'>('decile');
  const [thumbError, setThumbError] = useState(false);

  if (!data || data.status !== 'complete') {
    return (
      <div className="min-h-screen bg-paper text-ink flex items-center justify-center px-6">
        <div className="max-w-xl bg-white border border-rule p-10 text-center">
          <h1 className="font-serif text-3xl font-medium text-ink">
            The Probability of Victory
          </h1>
          <p className="mt-3 text-sm font-mono text-ink-muted">Analysis pending</p>
          <p className="mt-5 text-[15px] text-ink-secondary leading-relaxed">
            No verified pipeline output is currently available. Run{' '}
            <code className="font-mono text-xs bg-paper px-1.5 py-0.5">
              python3 pipeline/analyze.py
            </code>{' '}
            on the Kaggle Lichess dataset to populate{' '}
            <code className="font-mono text-xs bg-paper px-1.5 py-0.5">
              src/data/analysis.json
            </code>
            . No placeholder results are shown.
          </p>
        </div>
      </div>
    );
  }

  const m = data.test_evaluation;
  const p100 = data.model.parameters_per_100_points;
  const activeCalBins =
    calMode === 'decile' ? data.calibration_decile_bins : data.calibration_fixed_bins;

  const handleDownloadJson = () => {
    downloadFile(
      'probability-of-victory-results.json',
      JSON.stringify(data, null, 2),
      'application/json;charset=utf-8'
    );
  };

  return (
    <div className="min-h-screen bg-paper text-ink">
      {/* Top Bar Contract: exactly 3 zones, single row, whitespace-nowrap */}
      <header className="sticky top-0 z-30 bg-paper/95 backdrop-blur-sm border-b border-rule">
        <div className="max-w-[1200px] mx-auto px-6 sm:px-10 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="font-serif text-lg font-medium tracking-tight text-ink whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-lapis"
          >
            Probability of Victory
          </a>

          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-5 text-sm text-ink-secondary"
          >
            <a href="#overview" className="hover:text-ink hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Overview
            </a>
            <a href="#results" className="hover:text-ink hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Primary
            </a>
            <a href="#exploratory" className="hover:text-ink hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Exploratory
            </a>
            <a href="#uncertainty" className="hover:text-ink hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Uncertainty
            </a>
            <a href="#limitations" className="hover:text-ink hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Integrity
            </a>
            <a href="#chessboard" className="hover:text-ink hover:underline underline-offset-4 transition-colors whitespace-nowrap shrink-0">
              Chessboard
            </a>
          </nav>

          <div className="flex items-center shrink-0">
            <button
              type="button"
              onClick={handleDownloadJson}
              className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-ink text-white hover:bg-lapis transition-colors cursor-pointer whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-lapis focus-visible:ring-offset-2"
            >
              <ArrowDownToLine className="w-3.5 h-3.5" aria-hidden="true" />
              Download JSON
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="max-w-[1200px] mx-auto px-6 sm:px-10">
        {/* 1. HERO */}
        <section className="pt-12 pb-14 lg:pt-16 lg:pb-16">
          <div className="text-xs text-ink-muted flex flex-wrap items-center gap-x-2.5 gap-y-1 mb-5">
            <span className="font-medium text-ink">Shoriful Islam</span>
            <span aria-hidden="true">·</span>
            <span>COMSATS University Islamabad</span>
            <span aria-hidden="true">·</span>
            <span>Stanford Probability for AI final project</span>
          </div>

          <div className="grid lg:grid-cols-12 gap-10 lg:gap-12 items-stretch">
            <div className="lg:col-span-7 flex flex-col justify-between">
              <div>
                <h1 className="font-serif text-4xl sm:text-5xl lg:text-[3.35rem] leading-[1.08] font-medium tracking-tight text-ink [text-wrap:balance]">
                  The Probability of Victory: How Predictive Are Online Chess Ratings?
                </h1>
                <p className="mt-6 text-lg text-ink-secondary leading-relaxed max-w-2xl">
                  <strong className="font-semibold text-ink">Research question:</strong>{' '}
                  {data.project.research_question}
                </p>
                <p className="mt-4 text-[15px] text-ink-secondary leading-relaxed max-w-2xl">
                  Using {data.sample_flow.analyzed_games.toLocaleString()} deduplicated rated
                  Lichess games from a non-random, limited-sample Kaggle archive (August 2013 –
                  September 2017; CC0), we evaluate an immutable primary multinomial logistic
                  regression predicting White win, Draw, and Black win probabilities from signed
                  rating difference (White − Black).
                </p>
                <p className="mt-3 text-xs text-ink-muted leading-relaxed max-w-2xl">
                  Dataset sampled from selected users—not representative of all Lichess players or
                  current-era play. Separate exploratory and bootstrap sections appear below without
                  altering the frozen primary baseline.
                </p>
              </div>

              <div className="mt-8 flex flex-wrap items-center gap-4">
                <a
                  href="#results"
                  className="inline-flex items-center px-5 py-2.5 text-sm font-medium bg-lapis text-white hover:bg-[#172e6e] transition-colors whitespace-nowrap shrink-0"
                >
                  View primary findings
                </a>
                <a
                  href="#exploratory"
                  className="inline-flex items-center px-5 py-2.5 text-sm font-medium text-ink border border-rule bg-white hover:border-ink-muted transition-colors whitespace-nowrap shrink-0"
                >
                  Exploratory &amp; uncertainty
                </a>
              </div>
            </div>

            <div className="lg:col-span-5">
              <ProbabilityExplorer
                theta={data.model.theta_scaled_400}
                exploratory={exploratory}
                compact
              />
            </div>
          </div>

          {/* Full-width 4-column headline KPI strip below the hero split */}
          <dl className="mt-12 grid grid-cols-2 lg:grid-cols-4 border-y border-rule divide-y lg:divide-y-0 lg:divide-x divide-rule bg-white">
            <div className="p-6">
              <dt className="text-xs text-ink-muted">Analyzed rated games</dt>
              <dd className="mt-1.5 font-mono text-3xl font-medium text-ink tabular-nums">
                {data.sample_flow.analyzed_games.toLocaleString()}
              </dd>
              <p className="mt-1 text-xs text-ink-secondary tabular-nums">
                From {data.sample_flow.raw_rows.toLocaleString()} raw rows
              </p>
            </div>
            <div className="p-6">
              <dt className="text-xs text-ink-muted">Test accuracy (n = {m.n_test.toLocaleString()})</dt>
              <dd className="mt-1.5 font-mono text-3xl font-medium text-ink tabular-nums">
                {formatPct(m.accuracy, 1)}
              </dd>
              <p className="mt-1 text-xs text-ink-secondary tabular-nums">
                vs {formatPct(m.majority_class_accuracy, 1)} majority baseline
              </p>
            </div>
            <div className="p-6">
              <dt className="text-xs text-ink-muted">Multiclass log loss</dt>
              <dd className="mt-1.5 font-mono text-3xl font-medium text-ink tabular-nums">
                {m.log_loss_nat.toFixed(4)}
              </dd>
              <p className="mt-1 text-xs text-ink-secondary tabular-nums">
                vs {m.null_log_loss_nat.toFixed(4)} null (nats)
              </p>
            </div>
            <div className="p-6">
              <dt className="text-xs text-ink-muted">White-score ECE (deciles)</dt>
              <dd className="mt-1.5 font-mono text-3xl font-medium text-ink tabular-nums">
                {formatPct(m.decile_ece_white_score, 2)}
              </dd>
              <p className="mt-1 text-xs text-ink-secondary tabular-nums">
                Mean bias {formatSigned(m.overall_score_bias_actual_minus_pred, 4)}
              </p>
            </div>
          </dl>
        </section>

        {/* 2. RESEARCH OVERVIEW */}
        <section id="overview" className="py-12 lg:py-14">
          <SectionHeading
            number="02"
            title="Research Overview"
            subtitle="Motivation, methodology pipeline, and archival visual plate."
          />

          <MethodologyFlow
            rawRows={data.sample_flow.raw_rows}
            analyzedGames={data.sample_flow.analyzed_games}
            trainN={data.split.n_train}
            testN={data.split.n_test}
          />

          <div className="grid lg:grid-cols-12 gap-10 items-start">
            <div className="lg:col-span-7 space-y-4 text-[15px] leading-[1.75] text-ink-secondary max-w-prose">
              <p className="first-letter:text-5xl first-letter:font-serif first-letter:font-medium first-letter:text-ink first-letter:float-left first-letter:mr-3 first-letter:leading-[0.9] first-letter:mt-1">
                Online chess platforms assign every player a continuously updated numerical
                rating after each rated game. Because those numbers are meant to summarize
                playing strength, spectators and players routinely treat a rating gap as a
                direct forecast of who will win. Yet theoretical rating formulas—such as the
                classic Elo logistic expected-score curve—say nothing on their own about
                how a specific platform&rsquo;s empirical win, draw, and loss frequencies
                behave in practice, nor whether color advantage or draw rarity distort naive
                interpretations.
              </p>
              <p>
                Rather than assuming a theoretical formula describes real online play, this
                study treats the question empirically. We model the full three-outcome
                distribution—White win, Draw, and Black win—using multinomial logistic
                regression trained solely on earlier rated games and evaluated out-of-sample
                on later games. Evaluating both probabilistic scoring (multiclass log loss,
                Brier score) and expected-score calibration exposes what raw classification
                accuracy obscures, especially when draws occur in fewer than one in twenty
                games.
              </p>
            </div>

            <aside className="lg:col-span-5 space-y-6">
              {!thumbError ? (
                <figure className="bg-white border border-rule p-2.5">
                  <div className="aspect-[16/9] w-full overflow-hidden bg-paper">
                    <img
                      src={THUMBNAIL_SRC}
                      alt="Minimalist editorial illustration depicting a chess king and queen silhouetted beside three smooth probability curves on warm alabaster paper"
                      referrerPolicy="no-referrer"
                      onError={() => setThumbError(true)}
                      className="w-full h-full object-cover"
                    />
                  </div>
                  <figcaption className="mt-2 px-1 text-[11px] text-ink-muted leading-snug">
                    Editorial study plate (16:9). Conceptual motif illustrating three-outcome chess
                    probability modeling; not a plotted data figure.
                  </figcaption>
                </figure>
              ) : (
                <div className="bg-white border border-rule p-6 text-xs text-ink-muted">
                  Conceptual plate unavailable. View empirical figures in Sections 05–10 below.
                </div>
              )}

              <div className="grid sm:grid-cols-2 lg:grid-cols-1 gap-4 text-sm text-ink-secondary border-t border-rule pt-4">
                <div>
                  <h3 className="font-serif text-base font-medium text-ink">
                    Key Definitions
                  </h3>
                  <dl className="mt-2 space-y-2 text-xs leading-relaxed">
                    <div>
                      <dt className="font-medium text-ink">Lichess rating</dt>
                      <dd>Online Glicko-2 rating maintained by Lichess—not FIDE Elo and not comparable across platforms.</dd>
                    </div>
                    <div>
                      <dt className="font-medium text-ink">Rating difference (d)</dt>
                      <dd>Signed gap <code className="font-mono">white_rating − black_rating</code> (positive favors White).</dd>
                    </div>
                    <div>
                      <dt className="font-medium text-ink">White expected score</dt>
                      <dd>Weighted expected match score <code className="font-mono">P(W) + 0.5 × P(D)</code> ∈ [0, 1].</dd>
                    </div>
                    <div>
                      <dt className="font-medium text-ink">Multinomial logit</dt>
                      <dd>Linear log-odds model estimating all three outcome probabilities simultaneously by maximum likelihood.</dd>
                    </div>
                  </dl>
                </div>
              </div>
            </aside>
          </div>
        </section>

        {/* 3. DATASET & SOURCE INFORMATION */}
        <section id="dataset" className="py-12 lg:py-14">
          <SectionHeading
            number="03"
            title="Dataset and Source Information"
            subtitle="Primary archival source, sampling caveats, and observed time-control composition."
          />

          <div className="grid lg:grid-cols-12 gap-10 items-start">
            <div className="lg:col-span-6">
              <dl className="divide-y divide-rule border-y border-rule text-sm">
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">Dataset</dt>
                  <dd className="text-ink font-medium">{data.project.dataset_name}</dd>
                </div>
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">Collector / Author</dt>
                  <dd className="text-ink">{data.project.dataset_author}</dd>
                </div>
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">Source URL</dt>
                  <dd>
                    <a
                      href={data.project.dataset_url}
                      target="_blank"
                      rel="noreferrer"
                      className="text-lapis hover:underline inline-flex items-center gap-1 break-all"
                    >
                      kaggle.com/datasets/datasnaek/chess
                      <ExternalLink className="w-3 h-3 shrink-0" aria-hidden="true" />
                    </a>
                  </dd>
                </div>
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">License</dt>
                  <dd className="text-ink">{data.project.dataset_license}</dd>
                </div>
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">Access date</dt>
                  <dd className="font-mono text-xs text-ink pt-0.5">{data.project.access_date}</dd>
                </div>
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">File size / SHA-256</dt>
                  <dd className="font-mono text-xs text-ink-secondary break-all pt-0.5 tabular-nums">
                    {(data.project.input_file_size_bytes / (1024 * 1024)).toFixed(2)} MB · {data.project.input_sha256.slice(0, 16)}…
                  </dd>
                </div>
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">Observed span</dt>
                  <dd className="font-mono text-xs text-ink pt-0.5 tabular-nums">
                    {data.audit_highlights.timestamp_min_utc.slice(0, 10)} to {data.audit_highlights.timestamp_max_utc.slice(0, 10)}
                  </dd>
                </div>
                <div className="py-3.5 grid grid-cols-[150px_1fr] gap-4">
                  <dt className="text-ink-muted">Schema fields</dt>
                  <dd className="text-ink tabular-nums">
                    {data.audit_highlights.column_count} columns ·{' '}
                    <span className="text-ink-secondary">
                      no explicit <code className="font-mono text-xs">variant</code> or <code className="font-mono text-xs">speed</code> column
                    </span>
                  </dd>
                </div>
              </dl>

              <p className="mt-5 text-sm text-ink-secondary leading-relaxed">
                <strong className="font-semibold text-ink">Sampling &amp; provenance disclosure:</strong>{' '}
                This dataset was collected from selected Lichess users rather than randomly
                sampled from the entire Lichess population; results must not be generalized as
                representative of all Lichess players, rating tiers, or modern (e.g., 2025–2026)
                play. The <code className="font-mono text-xs">created_at</code> column records
                game creation time in Unix epoch milliseconds. Consecutive same-player games and a
                large spike at rating 1500 (785 White, 763 Black) are consistent with pre-game
                Lichess rating snapshots, though the CSV omits Glicko-2 RD/volatility fields and
                original scraper code, so exact API extraction details cannot be independently verified.
              </p>
            </div>

            <div className="lg:col-span-6 space-y-6">
              <div className="bg-white border border-rule p-5 sm:p-6">
                <h3 className="font-serif text-base font-medium text-ink">
                  Modern Time-Control Band Breakdown (Analyzed Rated Games)
                </h3>
                <p className="text-xs text-ink-muted mt-1 leading-relaxed">
                  Computed via Lichess&rsquo;s modern estimated-duration formula (base × 60 + 40 × increment).
                  Because Lichess grouped most Rapid-band games into Classical during 2013–2017 and no explicit
                  speed column exists, this dataset is <strong>not</strong> classified as Rapid only.
                </p>

                <dl className="mt-4 divide-y divide-rule text-xs">
                  {Object.entries(data.distributions.estimated_speed_bands).map(([band, info]) => {
                    const label =
                      band === 'rapid_band'
                        ? 'Rapid band (480–1,499 s)'
                        : band === 'classical_band'
                          ? 'Classical band (≥ 1,500 s)'
                          : band === 'blitz'
                            ? 'Blitz band (179–478 s)'
                            : band;
                    return (
                      <div key={band} className="py-2.5 flex items-center justify-between gap-4">
                        <dt className="text-ink-secondary">{label}</dt>
                        <dd className="font-mono text-ink tabular-nums">
                          {info.count.toLocaleString()} ({formatPct(info.share, 1)})
                        </dd>
                      </div>
                    );
                  })}
                </dl>

                <div className="mt-4 pt-4 border-t border-rule">
                  <div className="text-xs text-ink-muted mb-2">
                    Most frequent increment codes (rated deduplicated games)
                  </div>
                  <div className="grid grid-cols-2 sm:grid-cols-5 gap-2 text-xs font-mono tabular-nums">
                    {data.distributions.time_controls_top_10.slice(0, 5).map((tc) => (
                      <div key={tc.code} className="bg-paper border border-rule px-2.5 py-2">
                        <div className="text-ink font-medium">{tc.code}</div>
                        <div className="text-ink-muted text-[11px]">{formatPct(tc.share, 1)}</div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* 4. METHODOLOGY & MODEL EXPLANATION */}
        <section id="methodology" className="py-12 lg:py-14">
          <SectionHeading
            number="04"
            title="Methodology and Model Specification"
            subtitle="Unregularized multinomial logistic regression fitted by exact damped Newton-Raphson MLE on the chronological training split."
          />

          <div className="grid lg:grid-cols-12 gap-10 items-start">
            <div className="lg:col-span-6 space-y-6">
              <div className="bg-white border border-rule p-6">
                <h3 className="font-serif text-base font-medium text-ink">
                  Model Equations (Reference Class: Black Win)
                </h3>
                <div className="mt-4 space-y-3 font-mono text-xs sm:text-sm text-ink bg-paper border border-rule p-4 overflow-x-auto">
                  <div>d = white_rating − black_rating</div>
                  <div>ln[ P(white | d) / P(black | d) ] = α_W + β_W · (d / 400)</div>
                  <div>ln[ P(draw  | d) / P(black | d) ] = α_D + β_D · (d / 400)</div>
                  <div>E[White score | d] = P(white | d) + 0.5 × P(draw | d)</div>
                </div>
                <p className="mt-4 text-xs text-ink-secondary leading-relaxed">
                  Scaling by 400 rating points improves numerical conditioning during Newton-Raphson
                  optimization; below we report slopes scaled per 100 rating points for direct
                  interpretability. Observed outcomes are coded as White win (1.0), Draw (0.5),
                  and Black win (0.0). Optimization converged in{' '}
                  <span className="font-mono tabular-nums">{data.model.iterations}</span> iterations
                  (max |gradient| ={' '}
                  <span className="font-mono tabular-nums">
                    {data.model.max_abs_gradient.toExponential(2)}
                  </span>
                  ), with fixed random seed <span className="font-mono">{data.random_seed}</span>.
                </p>
              </div>

              {/* Chronological split visual */}
              <div className="bg-white border border-rule p-6">
                <h3 className="font-serif text-base font-medium text-ink">
                  Chronological 80/20 Train/Test Split
                </h3>
                <p className="text-xs text-ink-muted mt-1">
                  Sorted by (created_at_ms, id). Identical timestamps are never split across train and test.
                </p>
                <div className="mt-4 h-6 w-full flex border border-rule overflow-hidden">
                  <div
                    className="bg-lapis h-full flex items-center justify-center text-[11px] font-mono text-white tabular-nums"
                    style={{ width: `${data.split.actual_train_fraction * 100}%` }}
                  >
                    Train {formatPct(data.split.actual_train_fraction, 1)}
                  </div>
                  <div
                    className="bg-bronze h-full flex items-center justify-center text-[11px] font-mono text-white tabular-nums"
                    style={{ width: `${data.split.actual_test_fraction * 100}%` }}
                  >
                    Test
                  </div>
                </div>
                <dl className="mt-4 grid sm:grid-cols-2 gap-4 text-xs">
                  <div>
                    <dt className="text-ink-muted">Training set (n = {data.split.n_train.toLocaleString()})</dt>
                    <dd className="mt-0.5 font-mono text-ink tabular-nums">
                      {data.split.train_start_utc.slice(0, 10)} → {data.split.train_end_utc.slice(0, 10)}
                    </dd>
                    <dd className="text-ink-muted mt-0.5 tabular-nums">
                      Exact timestamps: {formatPct(data.split.train_exact_ts_share, 1)}
                    </dd>
                  </div>
                  <div>
                    <dt className="text-ink-muted">Held-out test set (n = {data.split.n_test.toLocaleString()})</dt>
                    <dd className="mt-0.5 font-mono text-ink tabular-nums">
                      {data.split.test_start_utc.slice(0, 10)} → {data.split.test_end_utc.slice(0, 10)}
                    </dd>
                    <dd className="text-ink-muted mt-0.5 tabular-nums">
                      Exact timestamps: {formatPct(data.split.test_exact_ts_share, 1)}
                    </dd>
                  </div>
                </dl>
              </div>
            </div>

            <div className="lg:col-span-6">
              <div className="bg-white border border-rule p-6">
                <h3 className="font-serif text-base font-medium text-ink">
                  Fitted Model Parameters (Per 100 Rating Points)
                </h3>
                <p className="text-xs text-ink-muted mt-1 mb-4">
                  Estimated on training split (n = {data.split.n_train.toLocaleString()}). Likelihood-ratio χ² ={' '}
                  <span className="font-mono tabular-nums">
                    {data.model.likelihood_ratio_chi2.toFixed(1)}
                  </span>{' '}
                  (df = 2, p &lt; 1e-100); train McFadden R² ={' '}
                  <span className="font-mono tabular-nums">
                    {data.model.mcfadden_pseudo_r2.toFixed(4)}
                  </span>.
                </p>

                <div className="overflow-x-auto">
                  <table className="w-full text-xs border-collapse min-w-[460px]">
                    <thead>
                      <tr className="border-y border-rule text-ink-muted text-left">
                        <th className="py-2.5 pr-3 font-medium">Log-odds contrast</th>
                        <th className="py-2.5 px-2 font-medium text-right">Estimate</th>
                        <th className="py-2.5 px-2 font-medium text-right">SE</th>
                        <th className="py-2.5 px-2 font-medium text-right">95% CI</th>
                        <th className="py-2.5 pl-2 font-medium text-right">p-value</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-rule font-mono tabular-nums">
                      {[
                        { label: 'White vs Black: Intercept', p: p100.white_intercept },
                        { label: 'White vs Black: per +100 pts', p: p100.white_slope_100 },
                        { label: 'Draw vs Black: Intercept', p: p100.draw_intercept },
                        { label: 'Draw vs Black: per +100 pts', p: p100.draw_slope_100 },
                      ].map(({ label, p }) => (
                        <tr key={label}>
                          <td className="py-3 pr-3 font-sans text-ink">{label}</td>
                          <td className="py-3 px-2 text-right text-ink font-medium">
                            {formatSigned(p.estimate, 4)}
                          </td>
                          <td className="py-3 px-2 text-right text-ink-secondary">
                            {p.std_error.toFixed(4)}
                          </td>
                          <td className="py-3 px-2 text-right text-ink-secondary whitespace-nowrap">
                            [{p.ci95_low.toFixed(3)}, {p.ci95_high.toFixed(3)}]
                          </td>
                          <td className="py-3 pl-2 text-right text-ink-secondary whitespace-nowrap">
                            {formatPValue(p.p_value)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                <p className="mt-4 pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed">
                  <strong>Reading the estimates:</strong> The positive White-vs-Black intercept (+0.0750,
                  p = 0.0002) indicates a modest empirical first-move advantage at equal ratings (~51.8%
                  expected White score). Each +100 rating-point advantage for White increases the log-odds
                  of White winning over Black by +0.4365 (an odds ratio of{' '}
                  <span className="font-mono">{Math.exp(p100.white_slope_100.estimate).toFixed(2)}×</span>)
                  and the log-odds of a draw over Black winning by +0.1868. Note that standard errors
                  assume independent observations and do not adjust for repeated players.
                </p>
              </div>
            </div>
          </div>
        </section>

        {/* 5. DATASET AUDIT & SAMPLE STATISTICS */}
        <section id="audit" className="py-12 lg:py-14">
          <SectionHeading
            number="05"
            title="Dataset Audit and Sample Statistics"
            subtitle="Complete conservation-of-games accounting, duplicate-ID forensic check, and empirical sample distributions."
          />

          <div className="bg-white border border-rule p-6 mb-8 overflow-x-auto">
            <div className="flex flex-wrap items-baseline justify-between gap-2 mb-4">
              <h3 className="font-serif text-base font-medium text-ink">
                Sample Construction &amp; Exclusion Ledger
              </h3>
              <span className="font-mono text-xs text-ink-muted tabular-nums">
                Conservation check: {data.sample_flow.raw_rows.toLocaleString()} = {data.sample_flow.analyzed_games.toLocaleString()} + {data.sample_flow.total_excluded.toLocaleString()}
              </span>
            </div>
            <table className="w-full text-sm border-collapse min-w-[560px]">
              <thead>
                <tr className="border-y border-rule text-xs text-ink-muted text-left">
                  <th className="py-2.5 pr-4 font-medium">Stage</th>
                  <th className="py-2.5 px-3 font-medium text-right">Remaining</th>
                  <th className="py-2.5 px-3 font-medium text-right">Removed</th>
                  <th className="py-2.5 pl-4 font-medium">Rule / note</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {data.sample_flow.steps.map((step) => (
                  <tr key={step.stage}>
                    <td className="py-3 pr-4 font-medium text-ink">{step.stage}</td>
                    <td className="py-3 px-3 text-right font-mono text-ink tabular-nums">
                      {step.count.toLocaleString()}
                    </td>
                    <td className="py-3 px-3 text-right font-mono text-ink-secondary tabular-nums">
                      {step.removed === 0 ? '—' : `−${step.removed.toLocaleString()}`}
                    </td>
                    <td className="py-3 pl-4 text-xs text-ink-secondary">{step.reason}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Audit highlights strip */}
          <dl className="grid grid-cols-2 lg:grid-cols-4 border-y border-rule divide-y lg:divide-y-0 lg:divide-x divide-rule bg-white mb-8">
            <div className="p-5">
              <dt className="text-xs text-ink-muted">Missing cells (raw CSV)</dt>
              <dd className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                {data.audit_highlights.total_missing_cells}
              </dd>
              <p className="mt-0.5 text-xs text-ink-secondary">Across all 16 columns</p>
            </div>
            <div className="p-5">
              <dt className="text-xs text-ink-muted">Duplicate ID rows</dt>
              <dd className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                {data.audit_highlights.extra_rows_from_duplicate_ids}
              </dd>
              <p className="mt-0.5 text-xs text-ink-secondary">
                {data.audit_highlights.conflicting_duplicate_ids_analytical} analytical conflicts
              </p>
            </div>
            <div className="p-5">
              <dt className="text-xs text-ink-muted">Excel-rounded timestamps</dt>
              <dd className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                {data.audit_highlights.scientific_notation_created_at_rows.toLocaleString()}
              </dd>
              <p className="mt-0.5 text-xs text-ink-secondary">
                {formatPct(data.audit_highlights.scientific_notation_created_at_rows / data.sample_flow.raw_rows, 1)} of raw rows
              </p>
            </div>
            <div className="p-5">
              <dt className="text-xs text-ink-muted">Unique players (dedup)</dt>
              <dd className="mt-1 font-mono text-2xl font-medium text-ink tabular-nums">
                {data.audit_highlights.unique_players_dedup.toLocaleString()}
              </dd>
              <p className="mt-0.5 text-xs text-ink-secondary">
                Mean {data.audit_highlights.mean_games_per_player} games/player
              </p>
            </div>
          </dl>

          <p className="text-sm text-ink-secondary leading-relaxed max-w-3xl mb-8">
            <strong className="font-semibold text-ink">Duplicate forensics:</strong> Of the{' '}
            {data.audit_highlights.unique_ids_duplicated} duplicated game IDs,{' '}
            {data.audit_highlights.conflicting_duplicate_ids_formatting} showed formatting-only
            differences—exclusively boolean casing (<code className="font-mono text-xs">TRUE</code> vs{' '}
            <code className="font-mono text-xs">True</code>) and scientific-notation rounding of{' '}
            <code className="font-mono text-xs">created_at</code>/<code className="font-mono text-xs">last_move_at</code>.
            Zero duplicate IDs conflicted on ratings, winners, victory status, player IDs, or moves.
            Deduplication deterministically retained the full-precision timestamp whenever available.
            Also note: {data.audit_highlights.turns_le_1_analyzed} analyzed rated games ended on turn 1
            (kept to avoid silently dropping rated outcomes; sensitivity check below confirms negligible impact).
          </p>

          <div className="grid lg:grid-cols-2 gap-8">
            <RatingDiffHistogramChart bins={data.distributions.rating_diff_histogram} />
            <SimpleBarChart
              title="Temporal Concentration of Analyzed Games"
              subtitle="Yearly totals for 2013–2016; monthly totals in 2017 (heavy recency skew)"
              items={data.distributions.temporal_distribution.map((t) => ({
                label: t.period,
                value: t.count,
              }))}
              barColor="bg-bronze"
              highlightLabel="2017-08"
            />
          </div>

          <div className="mt-8 bg-white border border-rule p-5 sm:p-6">
            <h3 className="font-serif text-base font-medium text-ink mb-3">
              Outcome Distribution Across Splits
            </h3>
            <div className="overflow-x-auto">
              <table className="w-full text-sm border-collapse min-w-[460px]">
                <thead>
                  <tr className="border-y border-rule text-xs text-ink-muted text-left">
                    <th className="py-2.5 pr-4 font-medium">Subset</th>
                    <th className="py-2.5 px-3 font-medium text-right">n</th>
                    <th className="py-2.5 px-3 font-medium text-right">White win</th>
                    <th className="py-2.5 px-3 font-medium text-right">Draw</th>
                    <th className="py-2.5 pl-3 font-medium text-right">Black win</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-rule font-mono text-xs tabular-nums">
                  {[
                    { label: 'All analyzed', n: data.sample_flow.analyzed_games, dist: data.distributions.overall_outcomes },
                    { label: 'Train (80%)', n: data.split.n_train, dist: data.distributions.train_outcomes },
                    { label: 'Test (20%)', n: data.split.n_test, dist: data.distributions.test_outcomes },
                  ].map((row) => (
                    <tr key={row.label}>
                      <td className="py-3 pr-4 font-sans text-sm text-ink">{row.label}</td>
                      <td className="py-3 px-3 text-right text-ink">{row.n.toLocaleString()}</td>
                      <td className="py-3 px-3 text-right text-lapis">
                        {row.dist.white.count.toLocaleString()} ({formatPct(row.dist.white.share, 1)})
                      </td>
                      <td className="py-3 px-3 text-right text-bronze">
                        {row.dist.draw.count.toLocaleString()} ({formatPct(row.dist.draw.share, 1)})
                      </td>
                      <td className="py-3 pl-3 text-right text-slate-deep">
                        {row.dist.black.count.toLocaleString()} ({formatPct(row.dist.black.share, 1)})
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* 6. RESULTS & EVALUATION (PRIMARY EXPERIMENT) */}
        <section id="results" className="py-12 lg:py-14">
          <SectionHeading
            number="06"
            title="Primary Findings: Out-of-Sample Evaluation"
            subtitle="Frozen primary baseline (Outcome ~ rating_difference) evaluated on the held-out chronological test set (August 25 – September 4, 2017; n = 3,093 rated games)."
          />

          <ProbabilityCurveChart
            curve={data.probability_curve}
            bands={data.rating_band_calibration}
          />

          <div className="mt-8 grid lg:grid-cols-12 gap-8">
            <div className="lg:col-span-5 bg-white border border-rule p-6">
              <h3 className="font-serif text-base font-medium text-ink mb-4">
                Test-Set Evaluation Summary
              </h3>
              <dl className="divide-y divide-rule text-sm">
                {[
                  ['Classification accuracy', formatPct(m.correct_predictions / m.n_test, 2), `${m.correct_predictions.toLocaleString()} / ${m.n_test.toLocaleString()}`],
                  ['Majority-class baseline', formatPct(m.majority_class_accuracy, 2), 'Always predict White'],
                  ['Decisive-game accuracy', formatPct(m.decisive_accuracy, 2), `n = ${m.decisive_games_n.toLocaleString()} non-draws`],
                  ['Multiclass log loss (nats)', m.log_loss_nat.toFixed(5), `Null: ${m.null_log_loss_nat.toFixed(5)}`],
                  ['Mean neg. log₁₀ likelihood', m.mean_neg_log10_likelihood.toFixed(5), 'Per test game'],
                  ['Test McFadden pseudo-R²', m.test_mcfadden_pseudo_r2.toFixed(5), 'vs train priors'],
                  ['Multiclass Brier score', m.multiclass_brier_score.toFixed(5), 'Lower is better'],
                  ['White-score Brier score', m.white_score_brier_score.toFixed(5), 'Score ∈ {0, 0.5, 1}'],
                ].map(([label, val, note]) => (
                  <div key={label} className="py-2.5 flex items-baseline justify-between gap-4">
                    <dt className="text-ink-secondary">{label}</dt>
                    <dd className="text-right">
                      <span className="font-mono font-medium text-ink tabular-nums">{val}</span>
                      <span className="block text-[11px] text-ink-muted tabular-nums">{note}</span>
                    </dd>
                  </div>
                ))}
              </dl>
            </div>

            <div className="lg:col-span-7 bg-white border border-rule p-6">
              <h3 className="font-serif text-base font-medium text-ink mb-1">
                Robustness &amp; Sensitivity Checks
              </h3>
              <p className="text-xs text-ink-muted mb-4">
                Each subset re-runs the chronological 80/20 split, MLE fit, and test evaluation independently.
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse min-w-[500px]">
                  <thead>
                    <tr className="border-y border-rule text-ink-muted text-left">
                      <th className="py-2.5 pr-3 font-medium">Subset</th>
                      <th className="py-2.5 px-2 font-medium text-right">n</th>
                      <th className="py-2.5 px-2 font-medium text-right">β_W / 100</th>
                      <th className="py-2.5 px-2 font-medium text-right">Acc.</th>
                      <th className="py-2.5 px-2 font-medium text-right">Log loss</th>
                      <th className="py-2.5 pl-2 font-medium text-right">ECE</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule font-mono tabular-nums">
                    <tr className="bg-paper/60">
                      <td className="py-3 pr-3 font-sans font-medium text-ink">Primary full sample</td>
                      <td className="py-3 px-2 text-right">{data.sample_flow.analyzed_games.toLocaleString()}</td>
                      <td className="py-3 px-2 text-right">+{p100.white_slope_100.estimate.toFixed(4)}</td>
                      <td className="py-3 px-2 text-right">{formatPct(m.accuracy, 1)}</td>
                      <td className="py-3 px-2 text-right">{m.log_loss_nat.toFixed(4)}</td>
                      <td className="py-3 pl-2 text-right">{formatPct(m.decile_ece_white_score, 2)}</td>
                    </tr>
                    {data.sensitivity_checks.map((s) => (
                      <tr key={s.label}>
                        <td className="py-3 pr-3 font-sans text-ink">
                          <div>{s.label}</div>
                          <div className="text-[11px] text-ink-muted">{s.description}</div>
                        </td>
                        <td className="py-3 px-2 text-right text-ink-secondary">{s.n_total.toLocaleString()}</td>
                        <td className="py-3 px-2 text-right text-ink-secondary">+{s.white_slope_100.toFixed(4)}</td>
                        <td className="py-3 px-2 text-right text-ink-secondary">{formatPct(s.accuracy, 1)}</td>
                        <td className="py-3 px-2 text-right text-ink-secondary">{s.log_loss_nat.toFixed(4)}</td>
                        <td className="py-3 pl-2 text-right text-ink-secondary">{formatPct(s.decile_ece_white_score, 2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-4 pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed">
                The White-vs-Black rating slope remains tightly consistent across all subsets
                (+0.4353 to +0.4472 per 100 rating points), indicating that the estimated rating-gap
                relationship is not driven by scientific-notation timestamps, single-turn games, or
                time-control band mix. Higher Classical-band ECE (6.41%) reflects its smaller test
                sample (n = {data.sensitivity_checks[3]?.n_test.toLocaleString()}).
              </p>
            </div>
          </div>
        </section>

        {/* 7. CALIBRATION VISUALIZATION */}
        <section id="calibration" className="py-12 lg:py-14">
          <div className="flex flex-wrap items-end justify-between gap-4 border-t border-ink/80 pt-5 mb-8">
            <div>
              <div className="text-xs font-mono text-ink-muted tabular-nums mb-2">
                Section 07
              </div>
              <h2 className="font-serif text-2xl sm:text-3xl font-medium tracking-tight text-ink">
                Expected White-Score Calibration
              </h2>
              <p className="mt-2.5 text-[15px] text-ink-secondary max-w-2xl leading-relaxed">
                Comparing mean predicted White expected score (P(White win) + 0.5 × P(Draw)) against
                mean actual White score (1, 0.5, or 0) across held-out test bins.
              </p>
            </div>

            <div className="inline-flex bg-white border border-rule p-0.5" role="group" aria-label="Calibration binning method">
              <button
                type="button"
                onClick={() => setCalMode('decile')}
                className={`px-3.5 py-2 text-xs font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                  calMode === 'decile' ? 'bg-lapis text-white' : 'text-ink-secondary hover:text-ink'
                }`}
              >
                Decile bins
              </button>
              <button
                type="button"
                onClick={() => setCalMode('fixed')}
                className={`px-3.5 py-2 text-xs font-medium cursor-pointer transition-colors whitespace-nowrap shrink-0 ${
                  calMode === 'fixed' ? 'bg-lapis text-white' : 'text-ink-secondary hover:text-ink'
                }`}
              >
                Fixed 0.10 bins
              </button>
            </div>
          </div>

          <div className="grid lg:grid-cols-12 gap-8 items-start">
            <div className="lg:col-span-7">
              <CalibrationChart bins={activeCalBins} mode={calMode} />
            </div>

            <div className="lg:col-span-5 bg-white border border-rule p-5 sm:p-6">
              <div className="flex items-baseline justify-between gap-2 border-b border-rule pb-3 mb-3">
                <h3 className="font-serif text-base font-medium text-ink">
                  Calibration Table
                </h3>
                <span className="font-mono text-xs text-ink-muted tabular-nums">
                  ECE = {formatPct(calMode === 'decile' ? m.decile_ece_white_score : m.fixed_width_ece_white_score, 2)}
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs border-collapse min-w-[340px]">
                  <thead>
                    <tr className="text-ink-muted text-left border-b border-rule">
                      <th className="py-2 pr-2 font-medium">{calMode === 'decile' ? 'Bin' : 'Range'}</th>
                      <th className="py-2 px-1.5 font-medium text-right">n</th>
                      <th className="py-2 px-1.5 font-medium text-right">Pred</th>
                      <th className="py-2 px-1.5 font-medium text-right">Actual</th>
                      <th className="py-2 pl-1.5 font-medium text-right">Gap</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-rule font-mono tabular-nums">
                    {activeCalBins.map((b, idx) => (
                      <tr key={idx}>
                        <td className="py-2 pr-2 text-ink">
                          {'bin_label' in b ? b.bin_label : `D${b.bin}`}
                        </td>
                        <td className="py-2 px-1.5 text-right text-ink-secondary">{b.n}</td>
                        <td className="py-2 px-1.5 text-right text-ink-secondary">
                          {b.mean_predicted_score.toFixed(3)}
                        </td>
                        <td className="py-2 px-1.5 text-right text-ink">
                          {b.mean_actual_score.toFixed(3)}
                        </td>
                        <td
                          className={`py-2 pl-1.5 text-right font-medium ${
                            b.residual_actual_minus_pred >= 0 ? 'text-lapis' : 'text-bronze'
                          }`}
                        >
                          {formatSigned(b.residual_actual_minus_pred, 3)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <p className="mt-4 pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed">
                Overall calibration is close on average (predicted {m.expected_white_score_mean.toFixed(4)} vs
                actual {m.actual_white_score_mean.toFixed(4)}, bias {formatSigned(m.overall_score_bias_actual_minus_pred, 4)}),
                though the held-out test set shows a mild S-shaped residual: stronger favorites
                slightly outperform model predictions while underdogs slightly underperform
                (e.g., Decile 2 gap −0.066, Decile 9 gap +0.043).
              </p>

              <p className="mt-3 pt-3 border-t border-rule text-xs text-ink-secondary leading-relaxed tabular-nums">
                <strong className="font-semibold text-ink">Expected-score vs. three-class calibration:</strong>{' '}
                Expected-score calibration evaluates only <span className="font-mono">P(W) + 0.5 × P(D)</span> and
                is <em>not</em> identical to calibrating all three class probabilities separately (errors
                can offset). Held-out one-vs-rest decile ECE by class: White win{' '}
                <span className="font-mono">{formatPct(m.class_decile_ece.white, 2)}</span>, Draw{' '}
                <span className="font-mono">{formatPct(m.class_decile_ece.draw, 2)}</span>, Black win{' '}
                <span className="font-mono">{formatPct(m.class_decile_ece.black, 2)}</span>.
              </p>
            </div>
          </div>
        </section>

        {/* 8. CONFUSION MATRIX */}
        <section id="confusion-matrix" className="py-12 lg:py-14">
          <SectionHeading
            number="08"
            title="Confusion Matrix"
          />
          <ConfusionMatrix
            labels={data.confusion_matrix.labels}
            counts={data.confusion_matrix.counts}
            rowNormalized={data.confusion_matrix.row_normalized}
          />
        </section>

        {/* 9. SECONDARY EXPLORATORY MODEL */}
        <section id="exploratory" className="py-12 lg:py-14">
          <SectionHeading
            number="09"
            title="Secondary Exploratory Experiment: Average Rating"
            subtitle="Isolated exploratory test adding average player rating alongside rating difference on the exact frozen split. Does not alter or replace the primary model."
          />
          <SecondaryComparisonSection data={exploratory} />
        </section>

        {/* 10. STATISTICAL UNCERTAINTY */}
        <section id="uncertainty" className="py-12 lg:py-14">
          <SectionHeading
            number="10"
            title="Statistical Uncertainty (Bootstrap Analysis)"
            subtitle="Percentile 95% confidence intervals from 2,000 resamples of the fixed held-out test set (random seed 42)."
          />
          <StatisticalUncertaintySection data={exploratory} />
        </section>

        {/* 11. LIMITATIONS & THREATS TO VALIDITY */}
        <section id="limitations" className="py-12 lg:py-14">
          <SectionHeading
            number="11"
            title="Dataset Integrity, Limitations and Threats to Validity"
            subtitle="Methodological and archival constraints that bound interpretation of these empirical findings."
          />

          <div className="grid md:grid-cols-2 gap-x-10 gap-y-8 border-t border-rule pt-6">
            <div>
              <h3 className="font-serif text-lg font-medium text-ink">
                1. Convenience sampling &amp; limited size
              </h3>
              <p className="mt-2 text-sm text-ink-secondary leading-relaxed tabular-nums">
                The Kaggle dataset was scraped from selected Lichess users rather than drawn
                randomly from the full platform, and covers a limited sample ({data.sample_flow.analyzed_games.toLocaleString()} rated
                games; {m.n_test.toLocaleString()} test games; 151 test draws). Findings cannot be
                generalized to all Lichess players, higher-rated tournament pools, or current-era play.
              </p>
            </div>

            <div>
              <h3 className="font-serif text-lg font-medium text-ink">
                2. Repeated players across train and test
              </h3>
              <p className="mt-2 text-sm text-ink-secondary leading-relaxed tabular-nums">
                Although the split is ordered chronologically by best-available timestamps,{' '}
                {data.split.overlapping_players} players appear in both sets, and{' '}
                {formatPct(data.split.test_games_with_train_player_share, 1)} (
                {data.split.test_games_with_train_player.toLocaleString()} / {data.split.n_test.toLocaleString()})
                of held-out test games involve at least one player seen during training (8.9% involve
                both players seen in training). Standard errors assume independent games and are
                therefore optimistic.
              </p>
            </div>

            <div>
              <h3 className="font-serif text-lg font-medium text-ink">
                3. Rounded timestamps &amp; split-boundary uncertainty
              </h3>
              <p className="mt-2 text-sm text-ink-secondary leading-relaxed tabular-nums">
                CSV lines 2–9,288 contain Excel-rounded 6-significant-digit timestamps (max rounding
                error verified against recoverable duplicates: 1.384 h). While all 516 conflicting
                duplicate IDs recovered exact copies, 7,068 unique analyzed rated games (45.7%) remain
                unrecoverably rounded. Ten test games (0.32% of test) have ±1.389 h uncertainty
                intervals straddling the split cutoff (worst-case shift: 20 games swap side lower-bound,
                0 upper-bound). Games also cluster heavily in 2017 rather than spanning 2013–2017 evenly.
              </p>
            </div>

            <div>
              <h3 className="font-serif text-lg font-medium text-ink">
                4. Missing variant, speed &amp; RD fields
              </h3>
              <p className="mt-2 text-sm text-ink-secondary leading-relaxed">
                The CSV omits explicit <code className="font-mono text-xs">variant</code>,{' '}
                <code className="font-mono text-xs">speed</code>, and Glicko-2 rating deviation (RD)
                columns. Standard chess is supported only indirectly by {data.audit_highlights.unique_eco_codes}{' '}
                ECO opening codes and move lists, and rating uncertainty (provisional accounts)
                cannot be filtered out.
              </p>
            </div>

            <div>
              <h3 className="font-serif text-lg font-medium text-ink">
                5. Single-predictor simplicity
              </h3>
              <p className="mt-2 text-sm text-ink-secondary leading-relaxed">
                Using only signed rating difference ignores absolute rating level (where draw rates
                rise strongly among stronger players), time-control effects, opening choice, and
                potential non-linearities in the tail of the difference distribution.
              </p>
            </div>

            <div>
              <h3 className="font-serif text-lg font-medium text-ink">
                6. Unverified causal or significance claims
              </h3>
              <p className="mt-2 text-sm text-ink-secondary leading-relaxed">
                Formal hypothesis tests were run only for the multinomial regression parameters
                (likelihood-ratio &amp; Wald tests under independence assumptions) and equal-rating
                decisive White wins (n = {data.distributions.equal_rating_games.n}, z ={' '}
                {data.distributions.equal_rating_games.z_stat_vs_50_50_decisive}, p ={' '}
                {data.distributions.equal_rating_games.two_sided_p_value}). The mild S-shaped test
                calibration residual is noted descriptively, not claimed as statistically significant.
              </p>
            </div>
          </div>
        </section>

        {/* 12. CONCLUSION */}
        <section id="conclusion" className="py-12 lg:py-14">
          <SectionHeading
            number="12"
            title="Conclusion"
          />
          <div className="max-w-3xl space-y-4 text-[15px] leading-[1.75] text-ink-secondary">
            <p>
              In this sample of {data.sample_flow.analyzed_games.toLocaleString()} rated Lichess
              games, the signed difference between White&rsquo;s and Black&rsquo;s online ratings
              carries substantial predictive signal—but far from deterministic certainty. On the
              chronologically held-out test set (n = {m.n_test.toLocaleString()}), a single-predictor
              multinomial logistic regression achieved{' '}
              <strong className="font-semibold text-ink">{formatPct(m.correct_predictions / m.n_test, 2)}</strong> accuracy
              (vs {formatPct(m.majority_class_accuracy, 2)} majority-class baseline), reduced
              multiclass log loss from {m.null_log_loss_nat.toFixed(5)} to{' '}
              <strong className="font-semibold text-ink">{m.log_loss_nat.toFixed(5)} nats</strong>{' '}
              (mean negative log₁₀ likelihood {m.mean_neg_log10_likelihood.toFixed(5)}), and tracked
              actual White expected scores within{' '}
              <strong className="font-semibold text-ink">{formatPct(m.decile_ece_white_score, 2)}</strong>{' '}
              weighted mean absolute error across decile bins.
            </p>
            <p>
              This model does <strong>not</strong> achieve reliable three-class classification:
              because draws make up just {formatPct(data.distributions.overall_outcomes.draw.share, 2)}{' '}
              of games, an argmax classifier predicts <strong>zero draws</strong> (Macro F1 = 0.4160,
              Balanced Accuracy = 42.69%). That weakness is distinct from White expected-score
              calibration (decile ECE = {formatPct(m.decile_ece_white_score, 2)}, overall bias{' '}
              {formatSigned(m.overall_score_bias_actual_minus_pred, 4)}), which measures only the
              weighted mean score <span className="font-mono">P(W) + 0.5 × P(D)</span> rather than
              three-class accuracy or per-class probability calibration.
            </p>
            <p>
              All findings describe only this selected-user archive of Lichess games from August
              2013 to September 2017 (heavily concentrated in 2017). They do not predict FIDE Elo
              outcomes, do not cover 2025–2026 games, and must not be generalized beyond the sampled
              users.
            </p>
          </div>
        </section>

        {/* 13. INTERACTIVE CHESSBOARD (STANDALONE DEMONSTRATION) */}
        <section id="chessboard" className="py-12 lg:py-14">
          <SectionHeading
            number="13"
            title="Interactive Chessboard"
            subtitle="Explore chess positions and legal moves interactively. This board is a separate demonstration and does not influence the research model."
          />
          <InteractiveChessboard />
        </section>

        {/* 14. REPRODUCIBILITY & SOURCE REFERENCES */}
        <section id="reproducibility" className="py-12 lg:py-16">
          <SectionHeading
            number="14"
            title="Reproducibility and Source References"
          />

          <div className="grid lg:grid-cols-12 gap-10">
            <div className="lg:col-span-7 space-y-5">
              <div className="bg-white border border-rule p-6">
                <h3 className="font-serif text-base font-medium text-ink mb-2">
                  Pipeline Reproduction Commands
                </h3>
                <p className="text-xs text-ink-secondary mb-3 leading-relaxed">
                  Requires Python 3.10+ (standard library only; no pip install needed). Place the
                  Kaggle CSV at <code className="font-mono text-[11px]">public/assets/aistudio/games_e7aadff1.csv</code>.
                  Fixed random seed: <span className="font-mono">42</span>. Raw and cleaned CSVs are
                  gitignored and never embedded in this site.
                </p>
                <pre className="bg-paper border border-rule p-4 font-mono text-[11px] sm:text-xs text-ink overflow-x-auto leading-relaxed">
{`# 1. Raw dataset audit
python3 pipeline/data_audit.py \\
  --input public/assets/aistudio/games_e7aadff1.csv \\
  --output pipeline/output/audit.json

# 2. Frozen primary pipeline (baseline_v1)
python3 pipeline/analyze.py \\
  --input public/assets/aistudio/games_e7aadff1.csv \\
  --output-dir pipeline/output \\
  --web-data-dir src/data

# 3. Secondary exploratory model (+ average_rating)
python3 pipeline/secondary_model.py

# 4. Paired bootstrap uncertainty (B = 2,000, seed 42)
python3 pipeline/uncertainty_analysis.py`}
                </pre>
                <div className="mt-4 flex flex-wrap gap-3">
                  <button
                    type="button"
                    onClick={handleDownloadJson}
                    className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-ink text-white hover:bg-lapis transition-colors cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <ArrowDownToLine className="w-3.5 h-3.5" aria-hidden="true" />
                    Download results JSON
                  </button>
                  <button
                    type="button"
                    onClick={() => downloadMetricsCsv(data)}
                    className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium bg-paper text-ink border border-rule hover:border-ink-muted transition-colors cursor-pointer whitespace-nowrap shrink-0"
                  >
                    <ArrowDownToLine className="w-3.5 h-3.5" aria-hidden="true" />
                    Download metrics CSV
                  </button>
                </div>
              </div>
            </div>

            <div className="lg:col-span-5">
              <h3 className="font-serif text-base font-medium text-ink mb-3">
                Verified References
              </h3>
              <ol className="space-y-3 text-xs text-ink-secondary leading-relaxed list-decimal list-inside">
                <li>
                  datasnaek (Mitchell J). <em>Chess Game Dataset (Lichess)</em>. Kaggle, CC0: Public
                  Domain. Accessed {data.project.access_date}.{' '}
                  <a
                    href={data.project.dataset_url}
                    target="_blank"
                    rel="noreferrer"
                    className="text-lapis hover:underline break-all"
                  >
                    {data.project.dataset_url}
                  </a>
                </li>
                <li>
                  Glickman, M. E. (2012). <em>Example of the Glicko-2 system</em>. Boston University
                  (documents the rating system used by Lichess).
                </li>
                <li>
                  Lichess. <em>Rating Systems &amp; FAQ</em> (time-control duration estimate and
                  Glicko-2 pool documentation).
                </li>
                <li>
                  McFadden, D. (1974). Conditional logit analysis of qualitative choice behavior.
                  In P. Zarembka (Ed.), <em>Frontiers in Econometrics</em>, pp. 105–142.
                </li>
                <li>
                  Brier, G. W. (1950). Verification of forecasts expressed in terms of probability.{' '}
                  <em>Monthly Weather Review</em>, 78(1), 1–3.
                </li>
              </ol>
            </div>
          </div>
        </section>
      </main>

      <footer className="border-t border-rule bg-paper-muted/50">
        <div className="max-w-[1200px] mx-auto px-6 sm:px-10 py-8 flex flex-wrap items-center justify-between gap-4 text-xs text-ink-muted">
          <span>
            The Probability of Victory · Shoriful Islam · COMSATS University Islamabad · Seed {data.random_seed}
          </span>
          <a
            href={data.project.dataset_url}
            target="_blank"
            rel="noreferrer"
            className="hover:text-ink underline underline-offset-4"
          >
            Kaggle Lichess Dataset (CC0)
          </a>
        </div>
      </footer>
    </div>
  );
}
