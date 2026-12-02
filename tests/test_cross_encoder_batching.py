from model_quality.retrieval.cross_encoder_reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self):
        self.calls = 0
        self.last_pairs = None

    def predict(self, pairs, batch_size, show_progress_bar):
        self.calls += 1
        self.last_pairs = list(pairs)
        return [float(len(doc)) for _, doc in pairs]


def test_rerank_many_uses_one_batched_predict_call():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model_name = 'fake'
    reranker.device = 'cpu'
    reranker.batch_size = 4
    reranker.model = FakeCrossEncoder()
    reranker.note = ''

    results = reranker.rerank_many(
        ['q1', 'q2'],
        ['a', 'long document', 'medium'],
        [[0, 1], [0, 2]],
    )
    assert reranker.model.calls == 1
    assert len(reranker.model.last_pairs) == 4
    assert results[0].rankings[0][0] == 1
    assert results[1].rankings[0][0] == 2


def test_rerank_many_keeps_stable_ties_across_model_calls():
    class BoundedModel:
        def __init__(self):
            self.sizes = []

        def predict(self, pairs, batch_size, show_progress_bar):
            self.sizes.append(len(pairs))
            return [0.5] * len(pairs)

    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model = BoundedModel()
    reranker.device = 'cpu'
    reranker.batch_size = 1
    candidates = [1, 0] * 40
    results = reranker.rerank_many(['one', 'empty'], ['a', 'b'], [candidates, []])
    assert max(reranker.model.sizes) == 32
    assert [doc_id for doc_id, _ in results[0].rankings] == candidates
    assert results[1].rankings == []
