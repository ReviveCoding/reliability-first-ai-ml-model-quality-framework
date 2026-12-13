import pytest


@pytest.fixture
def passing():
    return {
        'data_quality': dict(required_column_coverage=1, completeness=1, duplicate_rate=0, label_missing_rate=0,
                             date_validity=1, evidence_coverage=1),
        'split_integrity': dict(no_overlap=1, temporal_order_valid=1, product_calibration_class_coverage=1,
                                product_selection_class_coverage=1, product_test_class_coverage=1),
        'model_quality': dict(best_macro_f1=.7, best_pr_auc=.7, best_ece=.1, best_brier=.2, best_log_loss=.5,
                              worst_slice_f1=.5, unknown_target_rate=0, evaluated_rows=80,
                              macro_f1_ci_low=.5, selection_test_macro_f1_gap=.1),
        'evidence_quality': dict(recall_at_5=.95, mrr=.5, context_precision=.7),
        'drift': dict(max_psi=.1, training_serving_skew=0, min_ks_pvalue=.01),
        'genai_telemetry': dict(task_completion_rate=.9, latency_p95_ms=2000, regression_flag_rate=.05),
    }
