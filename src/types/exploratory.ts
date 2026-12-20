export interface StandardizedParamEstimate {
  estimate: number;
  std_error: number;
  z_stat: number;
  p_value: number;
  ci95_low: number;
  ci95_high: number;
}

export interface RawPer100ParamEstimate extends StandardizedParamEstimate {
  name: string;
  odds_ratio_per_100: number;
}

export interface ModelMetricsSummary {
  n_test: number;
  accuracy: number;
  multiclass_log_loss_nat: number;
  null_log_loss_nat: number;
  mean_neg_log10_likelihood: number;
  test_mcfadden_pseudo_r2: number;
  multiclass_brier_score: number;
  white_score_brier_score: number;
  macro_f1: number;
  weighted_f1: number;
  balanced_accuracy: number;
  expected_white_score_mean: number;
  actual_white_score_mean: number;
  overall_score_bias_actual_minus_pred: number;
  decile_ece_white_score: number;
  decile_mace_white_score: number;
  class_decile_ece: Record<'white' | 'draw' | 'black', number>;
  draw_predictions: number;
  p_draw_min: number;
  p_draw_median: number;
  p_draw_mean: number;
  p_draw_max: number;
}

export interface PerClassMetrics {
  support: number;
  predicted: number;
  tp: number;
  fp: number;
  fn: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface BootstrapMetricSummary {
  point_estimate: number | null;
  direction_convention?: string;
  defined_count: number;
  undefined_count: number;
  mean: number | null;
  std: number | null;
  min: number | null;
  ci95_low: number | null;
  p25: number | null;
  median: number | null;
  p75: number | null;
  ci95_high: number | null;
  max: number | null;
}

export interface PairedBootstrapMetric {
  primary_point: number;
  secondary_point: number;
  diff_secondary_minus_primary: number;
  direction_convention: 'higher_is_better' | 'lower_is_better';
  diff_definition: string;
  ci95_low: number;
  ci95_high: number;
  bootstrap_mean: number;
  bootstrap_std: number;
  ci_includes_zero: boolean;
  point_favors: string;
}

export interface PairedTableRow {
  metric: string;
  primary: number;
  secondary: number;
  diff_secondary_minus_primary: number;
  direction_convention: 'higher_is_better' | 'lower_is_better' | 'diagnostic_only';
  better_model: string;
}

export interface ExploratoryData {
  status: 'complete' | 'pending';
  experiment_id: string;
  secondary_config: {
    experiment_id: string;
    label: string;
    baseline_reference: string;
    cleaned_dataset_sha256: string;
    random_seed: number;
    formula_primary: string;
    formula_secondary: string;
    feature_definitions: {
      rating_difference: string;
      average_rating: string;
    };
    standardization_train_only: {
      rating_diff_mean: number;
      rating_diff_std: number;
      average_rating_mean: number;
      average_rating_std: number;
      pearson_r_train: number;
    };
    optimizer: string;
    regularization: string;
    reference_class: string;
    train_n: number;
    test_n: number;
    exact_split_ids_verified_vs_baseline_v1: boolean;
    missing_features_count: number;
  };
  secondary_convergence: {
    converged: boolean;
    iterations: number;
    max_abs_gradient: number;
    relative_max_gradient: number;
  };
  secondary_training_fit: {
    secondary_log_likelihood: number;
    primary_log_likelihood_refit_check: number;
    secondary_train_log_loss_nat: number;
    secondary_train_mcfadden_r2: number;
    secondary_train_aic: number;
    primary_train_aic: number;
    secondary_train_bic: number;
    primary_train_bic: number;
    nested_lr_chi2_vs_primary: number;
    nested_lr_df: number;
    nested_lr_p_value: number;
  };
  secondary_parameters_standardized: Record<
    | 'white_intercept'
    | 'white_rating_diff_z'
    | 'white_average_rating_z'
    | 'draw_intercept'
    | 'draw_rating_diff_z'
    | 'draw_average_rating_z',
    StandardizedParamEstimate
  >;
  secondary_parameters_raw_per_100: Record<
    | 'white_slope_diff_per_100'
    | 'white_slope_avg_per_100'
    | 'draw_slope_diff_per_100'
    | 'draw_slope_avg_per_100',
    RawPer100ParamEstimate
  >;
  secondary_test_evaluation: {
    metrics: ModelMetricsSummary;
    per_class: Record<'white' | 'draw' | 'black', PerClassMetrics>;
    confusion_matrix: {
      labels: ('white' | 'draw' | 'black')[];
      rows_meaning: string;
      cols_meaning: string;
      counts: number[][];
    };
  };
  primary_test_evaluation_check: {
    metrics: ModelMetricsSummary;
    per_class: Record<'white' | 'draw' | 'black', PerClassMetrics>;
    confusion_matrix: {
      labels: ('white' | 'draw' | 'black')[];
      rows_meaning: string;
      cols_meaning: string;
      counts: number[][];
    };
  };
  paired_table: PairedTableRow[];
  paired_test_log_loss_diff: {
    mean_secondary_minus_primary: number;
    se: number;
    z_stat: number;
    two_sided_p_value: number;
    sign_convention: string;
    caveat: string;
  };
  bootstrap: {
    replicates: number;
    random_seed: number;
    test_n: number;
    zero_denominator_convention: string;
    uncertainty_caveats: string[];
    primary_overall: Record<string, BootstrapMetricSummary>;
    primary_per_class: Record<'white' | 'draw' | 'black', Record<'precision' | 'recall' | 'f1', BootstrapMetricSummary>>;
    secondary_overall: Record<string, BootstrapMetricSummary>;
    secondary_per_class: Record<'white' | 'draw' | 'black', Record<'precision' | 'recall' | 'f1', BootstrapMetricSummary>>;
    paired_bootstrap: Record<string, PairedBootstrapMetric>;
  };
  observed_training_ranges: {
    rating_diff: [number, number];
    average_rating: [number, number];
  };
  coefficient_interpretation: {
    causality_warning: string;
    effect_of_standardization: string;
  };
}

export function predictSecondaryFromParams(
  params: ExploratoryData['secondary_parameters_standardized'],
  stdCfg: ExploratoryData['secondary_config']['standardization_train_only'],
  ratingDiff: number,
  averageRating: number
) {
  const zDiff = (ratingDiff - stdCfg.rating_diff_mean) / stdCfg.rating_diff_std;
  const zAvg = (averageRating - stdCfg.average_rating_mean) / stdCfg.average_rating_std;
  const etaW =
    params.white_intercept.estimate +
    params.white_rating_diff_z.estimate * zDiff +
    params.white_average_rating_z.estimate * zAvg;
  const etaD =
    params.draw_intercept.estimate +
    params.draw_rating_diff_z.estimate * zDiff +
    params.draw_average_rating_z.estimate * zAvg;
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
