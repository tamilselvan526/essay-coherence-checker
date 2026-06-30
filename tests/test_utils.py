"""
Unit tests for utils.py — Essay Coherence Checker
"""

import numpy as np
import pytest

from utils import (
    SentenceScore,
    _token_count,
    compute_consecutive_similarities,
    evaluate_coherence,
    split_into_sentences,
)


# ─────────────────────────────────────────────
#  Sentence Splitting Tests
# ─────────────────────────────────────────────

class TestSplitIntoSentences:
    def test_basic_split(self):
        text = "Hello world. This is a test. The sky is blue."
        result = split_into_sentences(text)
        assert len(result) >= 2

    def test_empty_string(self):
        assert split_into_sentences("") == []

    def test_whitespace_only(self):
        assert split_into_sentences("   \n\t  ") == []

    def test_single_sentence(self):
        result = split_into_sentences("This is one sentence.")
        assert len(result) == 1

    def test_multiple_sentences(self):
        text = "The cat sat on the mat. The dog barked loudly. Birds flew above."
        result = split_into_sentences(text)
        assert len(result) == 3

    def test_strips_whitespace_from_sentences(self):
        text = "First sentence.   Second sentence.   Third sentence."
        result = split_into_sentences(text)
        for s in result:
            assert s == s.strip()


# ─────────────────────────────────────────────
#  Token Count Helper Tests
# ─────────────────────────────────────────────

class TestTokenCount:
    def test_normal_sentence(self):
        assert _token_count("The quick brown fox") == 4

    def test_single_word(self):
        assert _token_count("hello") == 1

    def test_empty_string_minimum_one(self):
        # Should return at least 1 even for empty/punctuation-only strings
        assert _token_count("") == 1
        assert _token_count("...") == 1

    def test_with_punctuation(self):
        # Punctuation should not be counted as tokens
        count = _token_count("Hello, world!")
        assert count == 2


# ─────────────────────────────────────────────
#  Cosine Similarity Tests
# ─────────────────────────────────────────────

class TestComputeConsecutiveSimilarities:
    def test_empty_embeddings(self):
        result = compute_consecutive_similarities(np.array([]).reshape(0, 5))
        assert result == []

    def test_single_embedding(self):
        emb = np.array([[1.0, 0.0, 0.0]])
        result = compute_consecutive_similarities(emb)
        assert result == [None]

    def test_identical_vectors(self):
        v = np.array([[1.0, 0.5, 0.25]])
        emb = np.vstack([v, v])
        result = compute_consecutive_similarities(emb)
        assert result[0] is None
        assert abs(result[1] - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        v1 = np.array([[1.0, 0.0]])
        v2 = np.array([[0.0, 1.0]])
        emb = np.vstack([v1, v2])
        result = compute_consecutive_similarities(emb)
        assert result[0] is None
        assert abs(result[1] - 0.0) < 1e-6

    def test_zero_vector_returns_zero(self):
        v1 = np.array([[0.0, 0.0]])
        v2 = np.array([[1.0, 0.0]])
        emb = np.vstack([v1, v2])
        result = compute_consecutive_similarities(emb)
        # zero vector case should return 0.0, not NaN
        assert result[1] == 0.0

    def test_first_similarity_always_none(self):
        emb = np.random.rand(4, 10)
        result = compute_consecutive_similarities(emb)
        assert result[0] is None

    def test_returns_correct_count(self):
        emb = np.random.rand(5, 8)
        result = compute_consecutive_similarities(emb)
        assert len(result) == 5


# ─────────────────────────────────────────────
#  Coherence Evaluation Tests
# ─────────────────────────────────────────────

class TestEvaluateCoherence:
    def _sample_data(self):
        sentences = ["Sentence one.", "Sentence two.", "Sentence three."]
        similarities = [None, 0.8, 0.2]
        return sentences, similarities

    def test_returns_correct_tuple_length(self):
        sentences, similarities = self._sample_data()
        result = evaluate_coherence(sentences, similarities, threshold=0.3)
        assert len(result) == 4

    def test_first_sentence_not_low_coherence(self):
        sentences, similarities = self._sample_data()
        scored, _, _, _ = evaluate_coherence(sentences, similarities, threshold=0.3)
        assert scored[0].is_low_coherence is False
        assert scored[0].similarity_with_previous is None

    def test_low_coherence_flag_applied_correctly(self):
        sentences, similarities = self._sample_data()
        scored, _, _, _ = evaluate_coherence(sentences, similarities, threshold=0.3)
        # sim=0.8 >= 0.3 → NOT low coherence
        assert scored[1].is_low_coherence is False
        # sim=0.2 < 0.3 → IS low coherence
        assert scored[2].is_low_coherence is True

    def test_normalized_score_in_range(self):
        sentences, similarities = self._sample_data()
        _, _, normalized_score, _ = evaluate_coherence(sentences, similarities, threshold=0.3)
        assert 0 <= normalized_score <= 100

    def test_threshold_pass_pct_all_above(self):
        sentences = ["A.", "B.", "C."]
        similarities = [None, 0.9, 0.8]
        _, _, _, pct = evaluate_coherence(sentences, similarities, threshold=0.3)
        assert pct == 100.0

    def test_threshold_pass_pct_none_above(self):
        sentences = ["A.", "B.", "C."]
        similarities = [None, 0.1, 0.05]
        _, _, _, pct = evaluate_coherence(sentences, similarities, threshold=0.3)
        assert pct == 0.0

    def test_sentence_scores_count_matches(self):
        sentences, similarities = self._sample_data()
        scored, _, _, _ = evaluate_coherence(sentences, similarities, threshold=0.3)
        assert len(scored) == len(sentences)

    def test_all_none_similarities_returns_zero_avg(self):
        sentences = ["Only one."]
        similarities = [None]
        _, avg, _, _ = evaluate_coherence(sentences, similarities, threshold=0.3)
        assert avg == 0.0
