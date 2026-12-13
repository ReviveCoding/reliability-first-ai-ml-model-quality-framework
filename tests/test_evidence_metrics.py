import pandas as pd

from model_quality.retrieval.evidence_metrics import build_evidence_cases, evaluate_evidence_quality


def test_evidence_queries_do_not_leak_exact_narrative_text():
    df = pd.DataFrame({
        'product': ['Credit card', 'Mortgage'],
        'issue': ['Incorrect information', 'Managing account'],
        'state': ['NJ', 'NY'],
        'company_response_to_consumer': ['Closed with explanation', 'In progress'],
        'consumer_complaint_narrative': ['secret phrase alpha unique narrative', 'secret phrase beta unique narrative'],
    })
    cases = build_evidence_cases(df, n_cases=2)
    assert 'secret phrase alpha' not in cases['query'].iloc[0]
    metrics, detail = evaluate_evidence_quality(df)
    assert 0.0 <= metrics['context_precision'] <= 1.0
    assert 0.0 <= metrics['retrieval_miss_rate'] <= 1.0
    assert 'precision_at_k' in detail.columns


def test_retrieval_miss_counts_zero_and_claim_support_is_independent():
    import pytest

    from model_quality.retrieval.evidence_metrics import _aggregate, evaluate_claim_support

    details = pd.DataFrame({'final_hit_at_k': [True, False], 'final_rank': [1, None], 'final_precision_at_k': [1, 0]})
    assert _aggregate(details, 'final')['mrr'] == .5
    claims = pd.DataFrame({'claim_id': [1, 2], 'claim': ['A', 'B'], 'supported': [False, False]})
    assert evaluate_claim_support(claims)['unsupported_claim_rate'] == 1.0
    with pytest.raises(ValueError):
        evaluate_claim_support(details)
    with pytest.raises(ValueError):
        evaluate_claim_support(pd.concat([claims, claims]))
