# Evidence Quality Report

Correction. MRR includes all 150 queries, counting eight misses per method as zero. Each original hit-only MRR was multiplied by 142/150. The 10% retrieval miss ceiling is now expressed once as 90% minimum recall. Generated claims were not evaluated.

```json
{
  "recall_at_5": 0.9466666666666667,
  "mrr": 0.503,
  "context_precision": 0.412,
  "retrieval_miss_rate": 0.053333333333333344,
  "bm25_recall_at_5": 0.9466666666666667,
  "bm25_mrr": 0.6057777777777777,
  "bm25_context_precision": 0.2613333333333333,
  "rerank_recall_uplift": 0.0,
  "rerank_mrr_uplift": -0.10277777777777775,
  "rerank_context_precision_uplift": 0.15066666666666667,
  "cross_encoder_requested": true,
  "used_cross_encoder": true,
  "note": "",
  "case_count": 150
}
```
