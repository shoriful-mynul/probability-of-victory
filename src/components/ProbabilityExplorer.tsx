import { useState } from 'react';
import { formatPct, formatSigned, predictFromTheta } from '../types/analysis';
import { ExploratoryData, predictSecondaryFromParams } from '../types/exploratory';

interface ProbabilityExplorerProps {
  theta: number[];
  exploratory?: ExploratoryData;
  compact?: boolean;
}

const MIN_RATING = 100;
const MAX_RATING = 4000;

function parseRatingInput(raw: string): number | null {
  const trimmed = raw.trim();
  if (trimmed === '') return null;
  const num = Number(trimmed);
  if (!Number.isFinite(num)) return null;
  return Math.round(num);
}

export function ProbabilityExplorer({
  theta,
  exploratory,
  compact = false,
}: ProbabilityExplorerProps) {
  const [whiteRaw, setWhiteRaw] = useState('1600');
  const [blackRaw, setBlackRaw] = useState('1500');
  const [showSecondary, setShowSecondary] = useState(false);

  const whiteVal = parseRatingInput(whiteRaw);
  const blackVal = parseRatingInput(blackRaw);

  const whiteInvalid = whiteVal === null || whiteVal < MIN_RATING || whiteVal > MAX_RATING;
  const blackInvalid = blackVal === null || blackVal < MIN_RATING || blackVal > MAX_RATING;
  const hasInvalid = whiteInvalid || blackInvalid;

  const whiteRating = whiteVal ?? 1600;
  const blackRating = blackVal ?? 1500;
  const diff = whiteRating - blackRating;
  const avgRating = (whiteRating + blackRating) / 2;

  const primaryProbs = predictFromTheta(theta, diff);
  const secondaryProbs =
    exploratory && !hasInvalid
      ? predictSecondaryFromParams(
          exploratory.secondary_parameters_standardized,
          exploratory.secondary_config.standardization_train_only,
          diff,
          avgRating
        )
      : null;

  const diffRange = exploratory?.observed_training_ranges.rating_diff ?? [-1290, 1056];
  const avgRange = exploratory?.observed_training_ranges.average_rating ?? [816.5, 2475.5];

  const isDiffExtrapolating = !hasInvalid && (diff < diffRange[0] || diff > diffRange[1]);
  const isAvgExtrapolating =
    !hasInvalid && showSecondary && (avgRating < avgRange[0] || avgRating > avgRange[1]);

  const applyPreset = (w: number, b: number) => {
    setWhiteRaw(String(w));
    setBlackRaw(String(b));
  };

  const presets: { label: string; w: number; b: number }[] = [
    { label: '−300', w: 1350, b: 1650 },
    { label: '−100', w: 1500, b: 1600 },
    { label: 'Equal', w: 1500, b: 1500 },
    { label: '+100', w: 1600, b: 1500 },
    { label: '+300', w: 1750, b: 1450 },
  ];

  const diffLabel =
    diff === 0
      ? 'Equal ratings'
      : diff > 0
        ? `White +${diff} pts`
        : `Black +${Math.abs(diff)} pts`;

  const idPrefix = compact ? 'hero' : 'method';

  return (
    <div
      className={
        compact
          ? 'bg-white border border-rule p-6 flex flex-col justify-between h-full'
          : 'bg-white border border-rule p-6 sm:p-8'
      }
    >
      <div>
        <div className="flex items-baseline justify-between gap-4 border-b border-rule pb-3">
          <h3 className="font-serif text-lg font-medium text-ink">
            Fitted Probability Explorer
          </h3>
          <span className="font-mono text-xs text-ink-muted tabular-nums whitespace-nowrap shrink-0">
            Client-side only
          </span>
        </div>

        {/* White and Black rating inputs */}
        <div className="mt-4 grid grid-cols-2 gap-3">
          <div>
            <label
              htmlFor={`${idPrefix}-white-rating`}
              className="block text-xs text-ink-secondary mb-1"
            >
              White rating
            </label>
            <input
              id={`${idPrefix}-white-rating`}
              type="number"
              inputMode="numeric"
              min={MIN_RATING}
              max={MAX_RATING}
              step={10}
              value={whiteRaw}
              onChange={(e) => setWhiteRaw(e.target.value)}
              aria-invalid={whiteInvalid}
              className={`w-full px-3 py-2 font-mono text-base tabular-nums bg-paper border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-lapis ${
                whiteInvalid ? 'border-bronze text-bronze' : 'border-rule text-ink'
              }`}
            />
          </div>
          <div>
            <label
              htmlFor={`${idPrefix}-black-rating`}
              className="block text-xs text-ink-secondary mb-1"
            >
              Black rating
            </label>
            <input
              id={`${idPrefix}-black-rating`}
              type="number"
              inputMode="numeric"
              min={MIN_RATING}
              max={MAX_RATING}
              step={10}
              value={blackRaw}
              onChange={(e) => setBlackRaw(e.target.value)}
              aria-invalid={blackInvalid}
              className={`w-full px-3 py-2 font-mono text-base tabular-nums bg-paper border focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-lapis ${
                blackInvalid ? 'border-bronze text-bronze' : 'border-rule text-ink'
              }`}
            />
          </div>
        </div>

        {hasInvalid ? (
          <p role="alert" className="mt-2.5 text-xs text-bronze leading-relaxed">
            Enter whole Lichess ratings between {MIN_RATING} and {MAX_RATING} for both players to
            compute fitted probabilities.
          </p>
        ) : (
          <div className="mt-4 flex items-baseline justify-between gap-3">
            <div className="font-mono text-2xl sm:text-3xl font-medium text-ink tabular-nums tracking-tight">
              {diff > 0 ? `+${diff}` : diff}
              <span className="ml-2 text-xs font-normal text-ink-muted">
                avg {avgRating.toFixed(0)}
              </span>
            </div>
            <span className="text-xs text-ink-secondary whitespace-nowrap shrink-0">
              {diffLabel}
            </span>
          </div>
        )}

        <div className="mt-3">
          <label htmlFor={`${idPrefix}-diff-slider`} className="sr-only">
            Quickly adjust signed rating difference (keeps Black rating fixed)
          </label>
          <input
            id={`${idPrefix}-diff-slider`}
            type="range"
            min={-600}
            max={600}
            step={10}
            value={Math.max(-600, Math.min(600, diff))}
            onChange={(e) => {
              const nextDiff = Number(e.target.value);
              const nextWhite = Math.max(MIN_RATING, Math.min(MAX_RATING, blackRating + nextDiff));
              setWhiteRaw(String(nextWhite));
            }}
            className="research-slider"
          />
          <div className="mt-1.5 flex items-center justify-between text-[11px] font-mono text-ink-muted tabular-nums">
            <span>−600</span>
            <span>0</span>
            <span>+600</span>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap gap-1.5">
          {presets.map((p) => {
            const active = !hasInvalid && diff === p.w - p.b && whiteRating === p.w && blackRating === p.b;
            return (
              <button
                key={p.label}
                type="button"
                onClick={() => applyPreset(p.w, p.b)}
                className={`px-2.5 py-1 text-xs font-mono tabular-nums transition-colors cursor-pointer whitespace-nowrap shrink-0 border ${
                  active
                    ? 'bg-lapis text-white border-lapis'
                    : 'bg-paper text-ink-secondary border-rule hover:border-ink-muted'
                }`}
              >
                {p.label}
              </button>
            );
          })}
        </div>

        {exploratory && (
          <label className="mt-4 flex items-start gap-2.5 text-xs text-ink-secondary cursor-pointer select-none">
            <input
              type="checkbox"
              checked={showSecondary}
              onChange={(e) => setShowSecondary(e.target.checked)}
              className="mt-0.5 accent-lapis cursor-pointer"
            />
            <span>
              Compare exploratory secondary model (+ average rating)
            </span>
          </label>
        )}

        {(isDiffExtrapolating || isAvgExtrapolating) && (
          <p role="status" className="mt-3 text-xs text-bronze bg-paper border border-bronze/40 p-2.5 leading-relaxed">
            <strong>Extrapolation warning:</strong>{' '}
            {isDiffExtrapolating && (
              <>
                Rating difference ({diff > 0 ? `+${diff}` : diff}) lies outside the observed
                training range [{diffRange[0]}, +{diffRange[1]}].{' '}
              </>
            )}
            {isAvgExtrapolating && (
              <>
                Average rating ({avgRating.toFixed(1)}) lies outside the observed training range [
                {avgRange[0].toFixed(1)}, {avgRange[1].toFixed(1)}].
              </>
            )}
          </p>
        )}
      </div>

      {/* Primary model output */}
      <div className={`mt-5 ${hasInvalid ? 'opacity-40 pointer-events-none' : ''}`}>
        <div className="flex items-center justify-between text-[11px] text-ink-muted mb-1.5">
          <span className="font-medium text-ink">Primary model (diff only)</span>
          <span className="font-mono tabular-nums">
            E[score] = {primaryProbs.expectedWhiteScore.toFixed(3)}
          </span>
        </div>

        <div
          className="h-3 w-full flex overflow-hidden border border-rule"
          role="img"
          aria-label={`Primary model predicted probabilities: White win ${formatPct(primaryProbs.pWhite)}, Draw ${formatPct(primaryProbs.pDraw)}, Black win ${formatPct(primaryProbs.pBlack)}`}
        >
          <div
            className="bg-lapis h-full transition-all duration-150"
            style={{ width: `${primaryProbs.pWhite * 100}%` }}
          />
          <div
            className="bg-bronze h-full transition-all duration-150"
            style={{ width: `${primaryProbs.pDraw * 100}%` }}
          />
          <div
            className="bg-slate-deep h-full transition-all duration-150"
            style={{ width: `${primaryProbs.pBlack * 100}%` }}
          />
        </div>

        <dl className="mt-3.5 grid grid-cols-3 gap-3 border-t border-rule pt-3.5">
          <div>
            <dt className="text-xs text-ink-muted">White win</dt>
            <dd className="mt-0.5 font-mono text-lg font-medium text-lapis tabular-nums">
              {formatPct(primaryProbs.pWhite, 1)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-ink-muted">Draw</dt>
            <dd className="mt-0.5 font-mono text-lg font-medium text-bronze tabular-nums">
              {formatPct(primaryProbs.pDraw, 1)}
            </dd>
          </div>
          <div>
            <dt className="text-xs text-ink-muted">Black win</dt>
            <dd className="mt-0.5 font-mono text-lg font-medium text-slate-deep tabular-nums">
              {formatPct(primaryProbs.pBlack, 1)}
            </dd>
          </div>
        </dl>

        {showSecondary && secondaryProbs && (
          <div className="mt-4 pt-3.5 border-t border-rule border-dashed">
            <div className="flex items-center justify-between text-[11px] text-ink-muted mb-2">
              <span className="font-medium text-ink">
                Secondary exploratory (+ avg {avgRating.toFixed(0)})
              </span>
              <span className="font-mono tabular-nums">
                E[score] = {secondaryProbs.expectedWhiteScore.toFixed(3)}
              </span>
            </div>
            <dl className="grid grid-cols-3 gap-3 font-mono text-xs tabular-nums">
              <div className="text-lapis">
                <span className="font-medium">{formatPct(secondaryProbs.pWhite, 1)}</span>
                <span className="ml-1 text-ink-muted">
                  ({formatSigned((secondaryProbs.pWhite - primaryProbs.pWhite) * 100, 1)}pp)
                </span>
              </div>
              <div className="text-bronze">
                <span className="font-medium">{formatPct(secondaryProbs.pDraw, 1)}</span>
                <span className="ml-1 text-ink-muted">
                  ({formatSigned((secondaryProbs.pDraw - primaryProbs.pDraw) * 100, 1)}pp)
                </span>
              </div>
              <div className="text-slate-deep">
                <span className="font-medium">{formatPct(secondaryProbs.pBlack, 1)}</span>
                <span className="ml-1 text-ink-muted">
                  ({formatSigned((secondaryProbs.pBlack - primaryProbs.pBlack) * 100, 1)}pp)
                </span>
              </div>
            </dl>
          </div>
        )}

        <div className="mt-4 pt-3 border-t border-rule flex items-baseline justify-between gap-4">
          <span className="text-[11px] text-ink-muted leading-snug">
            Model-based illustration from 2013–2017 Lichess archive; not a guarantee.
          </span>
          <span className="font-mono text-xs text-ink-secondary tabular-nums whitespace-nowrap shrink-0">
            {formatSigned(primaryProbs.expectedWhiteScore - 0.5, 3)} vs 0.5
          </span>
        </div>
      </div>
    </div>
  );
}
