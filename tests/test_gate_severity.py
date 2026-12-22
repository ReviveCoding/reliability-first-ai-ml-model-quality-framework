from model_quality.gates.quality_gate import evaluate_gate


def test_small_gate_misses_review_not_block(passing):
    passing['model_quality'].update(best_macro_f1=0.58, best_log_loss=1.25)
    passing['genai_telemetry']['task_completion_rate'] = 0.78
    result = evaluate_gate(passing)
    assert result['status'] == 'REVIEW'
    assert result['severity_summary']['failed_count'] == 3


def test_large_gate_miss_blocks(passing):
    passing['model_quality'].update(best_macro_f1=0.10, best_log_loss=3.0)
    passing['genai_telemetry']['task_completion_rate'] = 0.20
    assert evaluate_gate(passing)['status'] == 'BLOCK'
