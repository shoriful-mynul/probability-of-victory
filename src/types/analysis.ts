export interface ParameterEstimate {
  name: string;
  estimate: number;
  std_error: number;
  z_stat: number;
  p_value: number;
  ci95_low: number;
  ci95_high: number;
}

export interface CalibrationDecileBin {
  bin: number;
  n: number;
  pred_min: number;
  pred_max: number;
  mean_predicted_score: number;
  mean_actual_score: number;
  residual_actual_minus_pred: number;
  abs_gap: number;
  actual_se: number;
  actual_ci95_low: number;
  actual_ci95_high: number;
  mean_rating_diff: number;
}

export interface CalibrationFixedBin {
  bin_label: string;
  bin_low: number;
  bin_high: number;
  n: number;
  mean_predicted_score: number;
  mean_actual_score: number;
  residual_actual_minus_pred: number;
  abs_gap: number;
  actual_se: number;
  actual_ci95_low: number;
  actual_ci95_high: number;
}

export interface RatingBandCalibration {
  band: string;
  n: number;
  mean_diff: number;
  actual_white_rate: number;
  actual_draw_rate: number;
  actual_black_rate: number;
  pred_white_rate: number;
  pred_draw_rate: number;
  pred_black_rate: number;
  actual_white_score: number;
  pred_white_score: number;
}

export interface ProbabilityCurvePoint {
  rating_diff: number;
  p_white: number;
  p_draw: number;
  p_black: number;
  expected_white_score: number;
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  label: string;
  count: number;
}

export interface NumericSummary {
  count: number;
  min: number;
  p05: number;
  p25: number;
  median: number;
  mean: number;
  std: number;
  p75: number;
  p95: number;
  max: number;
}

export interface SensitivityCheck {
  label: string;
  description: string;
  n_total: number;
  n_train: number;
  n_test: number;
  accuracy: number;
  log_loss_nat: number;
  decile_ece_white_score: number;
  white_slope_100: number;
  draw_slope_100: number;
  mcfadden_r2_train: number;
}

export interface AnalysisData {
  status: 'complete' | 'pending';
  schema_version: string;
  generated_at_utc: string;
  random_seed: number;
  project: {
    title: string;
    research_question: string;
    dataset_name: string;
    dataset_author: string;
    dataset_url: string;
    dataset_license: string;
    access_date: string;
    input_sha256: string;
    input_file_size_bytes: number;
  };
  sample_flow: {
    raw_rows: number;
    unique_ids: number;
    exclusions: Record<string, number>;
    total_excluded: number;
    analyzed_games: number;
    conservation_verified: boolean;
    steps: { stage: string; count: number; removed: number; reason: string }[];
  };
  split: {
    strategy: string;
    target_train_fraction: number;
    actual_train_fraction: number;
    actual_test_fraction: number;
    n_total: number;
    n_train: number;
    n_test: number;
    boundary_tie_group_size: number;
    boundary_group_assigned_to: string;
    train_start_utc: string;
    train_end_utc: string;
    test_start_utc: string;
    test_end_utc: string;
    train_exact_ts_share: number;
    test_exact_ts_share: number;
    limitation: string;
    train_players_unique: number;
    test_players_unique: number;
    overlapping_players: number;
    test_games_with_train_player: number;
    test_games_with_train_player_share: number;
  };
  distributions: {
    overall_outcomes: Record<'white' | 'draw' | 'black', { count: number; share: number }>;
    train_outcomes: Record<'white' | 'draw' | 'black', { count: number; share: number }>;
    test_outcomes: Record<'white' | 'draw' | 'black', { count: number; share: number }>;
    victory_status_analyzed: Record<string, number>;
    rating_diff_stats: NumericSummary;
    white_rating_stats: NumericSummary;
    black_rating_stats: NumericSummary;
    rating_diff_histogram: HistogramBin[];
    avg_rating_histogram: HistogramBin[];
    temporal_distribution: { period: string; count: number; granularity: string }[];
    time_controls_top_10: { code: string; count: number; share: number }[];
    estimated_speed_bands: Record<string, { count: number; share: number }>;
    equal_rating_games: {
      n: number;
      white: number;
      draw: number;
      black: number;
      decisive_white_share: number;
      mean_white_score: number;
      z_stat_vs_50_50_decisive: number;
      two_sided_p_value: number;
    };
  };
  audit_highlights: {
    column_count: number;
    columns: string[];
    total_missing_cells: number;
    exact_duplicate_rows: number;
    unique_ids_duplicated: number;
    extra_rows_from_duplicate_ids: number;
    conflicting_duplicate_ids_formatting: number;
    conflicting_duplicate_ids_analytical: number;
    scientific_notation_created_at_rows: number;
    has_variant_column: boolean;
    has_explicit_speed_column: boolean;
    unique_eco_codes: number;
    unique_players_dedup: number;
    mean_games_per_player: number;
    median_games_per_player: number;
    top_10_players: { player_id: string; games: number }[];
    turns_le_1_raw: number;
    turns_le_1_analyzed: number;
    timestamp_min_utc: string;
    timestamp_max_utc: string;
  };
  model: {
    converged: boolean;
    iterations: number;
    max_abs_gradient: number;
    predictor_scale: number;
    reference_class: string;
    train_log_likelihood: number;
    train_null_log_likelihood: number;
    train_log_loss: number;
    mcfadden_pseudo_r2: number;
    likelihood_ratio_chi2: number;
    likelihood_ratio_df: number;
    likelihood_ratio_p_value: number;
    train_aic: number;
    train_bic: number;
    theta_scaled_400: number[];
    parameters_per_400_points: Record<string, ParameterEstimate>;
    parameters_per_100_points: Record<string, ParameterEstimate>;
    parameters_per_1_point: Record<string, ParameterEstimate>;
  };
  test_evaluation: {
    n_test: number;
    accuracy: number;
    correct_predictions: number;
    majority_class_baseline: string;
    majority_class_accuracy: number;
    accuracy_gain_over_majority: number;
    decisive_games_n: number;
    decisive_accuracy: number;
    log_loss_nat: number;
    null_log_loss_nat: number;
    log_loss_reduction_nat: number;
    mean_neg_log10_likelihood: number;
    test_mcfadden_pseudo_r2: number;
    multiclass_brier_score: number;
    white_score_brier_score: number;
    expected_white_score_mean: number;
    actual_white_score_mean: number;
    overall_score_bias_actual_minus_pred: number;
    decile_ece_white_score: number;
    decile_mace_white_score: number;
    fixed_width_ece_white_score: number;
    class_decile_ece: Record<'white' | 'draw' | 'black', number>;
    mean_predicted_probs: Record<'white' | 'draw' | 'black', number>;
    max_predicted_draw_prob: number;
    draws_ever_argmax: boolean;
  };
  predicted_class_distribution: Record<'white' | 'draw' | 'black', { count: number; share: number }>;
  confusion_matrix: {
    labels: ('white' | 'draw' | 'black')[];
    rows_meaning: string;
    cols_meaning: string;
    counts: number[][];
    row_normalized: number[][];
  };
  calibration_decile_bins: CalibrationDecileBin[];
  calibration_fixed_bins: CalibrationFixedBin[];
  rating_band_calibration: RatingBandCalibration[];
  probability_curve: ProbabilityCurvePoint[];
  sensitivity_checks: SensitivityCheck[];
}

export function predictFromTheta(theta: number[], ratingDiff: number) {
  const x = ratingDiff / 400;
  const etaW = theta[0] + theta[1] * x;
  const etaD = theta[2] + theta[3] * x;
  const m = Math.max(etaW, etaD, 0);
  const eW = Math.exp(etaW - m);
  const eD = Math.exp(etaD - m);
  const eB = Math.exp(-m);
  const s = eW + eD + eB;
  const pWhite = eW / s;
  const pDraw = eD / s;
  const pBlack = eB / s;
  return {
    pWhite,
    pDraw,
    pBlack,
    expectedWhiteScore: pWhite + 0.5 * pDraw,
  };
}

export function formatPct(val: number, digits = 1): string {
  return `${(val * 100).toFixed(digits)}%`;
}

export function formatSigned(val: number, digits = 3): string {
  const prefix = val > 0 ? '+' : '';
  return `${prefix}${val.toFixed(digits)}`;
}

export function formatPValue(p: number): string {
  if (p < 1e-100) return '< 1e-100';
  if (p < 0.001) return p.toExponential(2);
  return p.toFixed(4);
}
