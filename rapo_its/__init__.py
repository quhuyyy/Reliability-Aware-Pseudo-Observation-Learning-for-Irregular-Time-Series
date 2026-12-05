"""RAPO-ITS: Reliability-Aware Pseudo-Observation Learning for Irregular Time Series.

mTAN imputer with calibrated uncertainty, reliability-weighted pseudo-observations, a
reliability-aware classifier, minority-class latent augmentation (Block 7) and guarded
imputer feedback (Block 8). Every v8 behavioural change is marked ``# v8-S<n>`` and is
behind a CFG flag; ``set_legacy_fix9(cfg)`` restores the fix9 behaviour.

``import rapo_its`` has no side effects (no data reads, no GPU work, no directories).
The full API is re-exported here, e.g. ``rapo_its.cfg``, ``rapo_its.train_imputer_phase``.
"""

from rapo_its.config import (  # noqa: F401
    NOTEBOOK_VERSION,
    _default_local_root,
    _DEFAULT_LOCAL_ROOT,
    CFG,
    cfg,
    BANDS,
    BAND2IDX,
    DIM,
    FEAT_DIM,
    GLOBAL_DIM,
    HOLDOUT_STRATEGIES,
    LEGACY_FIX9_VALUES,
    set_legacy_fix9,
    apply_overrides,
    _json_safe,
    cfg_to_json_dict,
    dump_cfg_json,
    get_global_dim,
    out_path,
)
from rapo_its.state import (  # noqa: F401
    OBJECT_SPAN_DAYS,
    set_band_scaler,
    set_current_calibrator,
    get_current_calibrator,
    register_object_spans,
)
from rapo_its.utils import (  # noqa: F401
    stable_seed,
    code_hash,
    _deadline_passed,
    deterministic_mc,
    rng_isolated,
    latent_mc_noise,
    seed_everything,
    unwrap_model,
    maybe_data_parallel,
    load_unwrapped_state,
    safe_display,
    _nan_get,
    _safe_corr_np,
)
from rapo_its.data.loading import (  # noqa: F401
    resolve_root,
    load_all_splits,
    fit_band_scaler,
    apply_band_scaler,
    add_mjd_calendar_columns,
    _scaler_maps,
    add_raw_flux_columns_from_norm,
    add_holdout_raw_flux_columns,
    fit_global_stats,
)
from rapo_its.data.export import (  # noqa: F401
    prepare_pseudo_point_frame,
    prepare_real_point_frame,
    build_real_plus_pseudo_points,
)
from rapo_its.data.mtan_dataset import (  # noqa: F401
    MallornMTANDataset,
    collate_mtan,
    make_loader,
)
from rapo_its.models.mtan import (  # noqa: F401
    multiTimeAttention,
    enc_mtan_rnn,
    dec_mtan_rnn,
)
from rapo_its.models.classifier import (  # noqa: F401
    ReliabilityAttentionPooling,
    ReliabilityModelC,
)
from rapo_its.imputation.losses import (  # noqa: F401
    log_normal_pdf,
    normal_kl,
    mean_squared_error,
    subsample_timepoints,
    compute_losses,
    model_forward,
    object_confidence_weights,
    iwae_object_loss,
)
from rapo_its.imputation.masks import (  # noqa: F401
    _object_span_days,
    _pseudo_regime_choice,
    make_fixed_interpolation_mask,
    block8_validation_mask_seeds,
    pretrain_selection_mask_seeds,
)
from rapo_its.imputation.evaluation import (  # noqa: F401
    predict_masked_mean,
    evaluate_masked_interpolation,
    evaluate_masked_interpolation_multi,
    evaluate_selection_metrics,
    selection_metric_fields,
    evaluate_imputation_holdout_detailed,
    summarize_imputation_quality,
    _prefixed,
    grouped_imputation_report,
)
from rapo_its.imputation.calibration import (  # noqa: F401
    _calibrator_params,
    calibrated_variance,
    _imputation_nll_np,
    _calibration_objective,
    fit_imputation_uncertainty_calibrator,
    apply_imputation_uncertainty_calibration,
    calibrate_and_save_imputation_holdout,
    fit_calibrator_on_selection_mask,
)
from rapo_its.imputation.training import (  # noqa: F401
    train_imputer_phase,
)
from rapo_its.imputation.pseudo_points import (  # noqa: F401
    encode_object,
    generate_pseudo_points,
    filter_pseudo_by_train_uncertainty,
    fit_reliability_var_tau,
    resolve_reliability_var_tau,
    compute_pseudo_reliability,
    summarize_pseudo_reliability,
    summarize_pseudo_uncertainty,
    generate_filtered_pseudo_map,
)
from rapo_its.classification.dataset import (  # noqa: F401
    ReliabilitySequenceDataset,
    collate_classifier,
    make_classifier_loader,
    move_classifier_batch,
    build_classifier_datasets,
    build_loaders_for_model_c,
)
from rapo_its.classification.calibration import (  # noqa: F401
    collect_classifier_logits,
    fit_temperature_scaling,
    _inverse_softplus,
    fit_platt_scaling,
    fit_classifier_calibration,
    calibrated_positive_probability,
    calibration_summary,
    classifier_probabilities,
    _classifier_probability_runs,
)
from rapo_its.classification.metrics import (  # noqa: F401
    choose_validation_threshold,
    choose_f1_threshold,
    binary_metrics,
    classifier_confusion_matrix_frame,
    summarize_classifier_uncertainty,
    make_confidence_map_from_entropy,
)
from rapo_its.pipeline.selection import (  # noqa: F401
    em_uncertainty_score,
    em_classifier_selection_score,
    block7_classifier_loop_score,
    should_update_best_classifier,
)
from rapo_its.classification.training import (  # noqa: F401
    train_classifier,
    classifier_mask_reliability_loss,
    train_classifier_em,
)
from rapo_its.classification.evaluation import (  # noqa: F401
    evaluate_model_c_on_splits,
)
from rapo_its.augmentation.fake_trajectories import (  # noqa: F401
    infer_block7_minority_label,
    _empty_block7_fake_summary,
    build_block7_class_latent_bank,
    select_block7_minority_sources,
    _add_same_band_fake_gaps,
    generate_fake_trajectories,
    filter_fake_trajectories,
    filter_fake_by_classifier_usefulness,
    generate_filtered_fake_trajectory_map,
    summarize_fake_reliability,
    fake_bank_max_objects,
    cap_fake_bank,
    update_fake_bank,
    update_block7_generator_feedback,
    summarize_block7_generator_feedback,
)
from rapo_its.feedback.guarded_update import (  # noqa: F401
    block8_relative_object_reliability,
    build_block8_pseudo_target_store,
    _set_fix9_candidate_seed,
    _block8_proximal_penalty,
    _block8_pseudo_auxiliary_loss,
    train_fix9_imputer_candidate,
    select_fix9_block8_candidate,
    run_fix9_block8_candidates,
)
from rapo_its.pipeline.reporting import (  # noqa: F401
    build_framework_progress_row,
    save_framework_progress_reports,
)
from rapo_its import state  # noqa: F401,E402

__version__ = NOTEBOOK_VERSION
