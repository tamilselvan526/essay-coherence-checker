"""
Utility functions for the Essay Coherence Checker project.

Contains helpers for text loading, sentence splitting using spaCy/NLTK,
generating TF-IDF & BERT embeddings, computing cosine similarity,
and writing reports.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cosine
from sklearn.feature_extraction.text import TfidfVectorizer

import config

logger = logging.getLogger("coherence_checker.utils")


@dataclass
class SentenceScore:
    """Stores coherence details for a single sentence.

    Attributes:
        sentence: The text of the sentence.
        similarity_with_previous: Cosine similarity with the preceding sentence
                                  (None if it is the first sentence).
        is_low_coherence: Flag indicating if similarity falls below threshold.
    """

    sentence: str
    similarity_with_previous: Optional[float]
    is_low_coherence: bool


def read_text_from_file(file_path: str) -> str:
    """Read and return text content from a file path.

    Args:
        file_path: Absolute or relative path to the text file.

    Returns:
        The stripped contents of the text file as a string.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"Failed to find input file at: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info(f"Successfully loaded input text from: {file_path}")
    return path.read_text(encoding="utf-8").strip()


def split_into_sentences(text: str) -> List[str]:
    """Split input text into sentences using spaCy with NLTK fallback.

    Ensures robust sentence boundary detection by leveraging spaCy's
    sentencizer. If spaCy cannot load or is not installed, falls back
    to NLTK's sent_tokenize.

    Args:
        text: Raw text block to split.

    Returns:
        A list of clean, non-empty sentences.
    """
    clean_text = " ".join(text.split())
    if not clean_text:
        logger.warning("Empty text input provided to split_into_sentences.")
        return []

    logger.debug("Attempting sentence splitting using spaCy...")
    try:
        import spacy

        try:
            # Try configured language model first
            nlp = spacy.load(config.SPACY_MODEL_NAME)
            logger.debug(f"Loaded spaCy model: {config.SPACY_MODEL_NAME}")
        except Exception:
            # Fallback to blank model with sentencizer if full model isn't installed
            logger.debug(f"spaCy model '{config.SPACY_MODEL_NAME}' not found. Loading blank 'en' pipeline...")
            nlp = spacy.blank("en")
            if "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")

        doc = nlp(clean_text)
        sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
        if sentences:
            logger.info(f"Split text into {len(sentences)} sentences using spaCy.")
            return sentences
    except Exception as exc:
        logger.debug(f"spaCy sentence splitting failed ({exc}). Falling back to NLTK...")

    # NLTK Fallback
    try:
        import nltk
        from nltk.tokenize import sent_tokenize

        # Check and download nltk data if necessary
        try:
            nltk.data.find("tokenizers/punkt")
        except LookupError:
            logger.info("NLTK 'punkt' data missing. Downloading package...")
            nltk.download("punkt", quiet=True)

        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            logger.info("NLTK 'punkt_tab' data missing. Downloading package...")
            nltk.download("punkt_tab", quiet=True)

        sentences = [s.strip() for s in sent_tokenize(clean_text) if s.strip()]
        logger.info(f"Split text into {len(sentences)} sentences using NLTK fallback.")
        return sentences
    except Exception as nltk_exc:
        logger.critical(f"All sentence tokenizers failed to load. NLTK error: {nltk_exc}")
        # Simplistic regex fallback if both libraries fail
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean_text) if s.strip()]
        logger.info(f"Split text into {len(sentences)} sentences using regex fallback.")
        return sentences


def get_tfidf_embeddings(sentences: List[str]) -> np.ndarray:
    """Convert a list of sentences into TF-IDF vectors.

    Args:
        sentences: List of sentences to vectorize.

    Returns:
        A NumPy array of TF-IDF feature vectors.
    """
    logger.debug("Generating TF-IDF embeddings...")
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(sentences)
    return matrix.toarray()


def get_bert_embeddings(sentences: List[str], model_name: str = config.BERT_MODEL_NAME) -> np.ndarray:
    """Convert a list of sentences into sentence-transformer BERT embeddings.

    Args:
        sentences: List of sentences to embed.
        model_name: Name of the pre-trained SentenceTransformer model.

    Returns:
        A NumPy array of embedding vectors.

    Raises:
        ImportError: If 'sentence-transformers' package is missing.
    """
    logger.debug(f"Generating BERT embeddings using model: {model_name}...")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        logger.critical("sentence-transformers package is missing from execution environment.")
        raise ImportError(
            "sentence-transformers is not installed. "
            "Please install it using: pip install sentence-transformers"
        ) from exc

    # Suppress verbose transformers warning if possible
    model = SentenceTransformer(model_name)
    embeddings = model.encode(sentences, convert_to_numpy=True)
    logger.debug(f"Successfully generated BERT embeddings with shape {embeddings.shape}")
    return embeddings


def build_embeddings(sentences: List[str], method: str = config.DEFAULT_METHOD) -> np.ndarray:
    """Build sentence embeddings based on the selected method.

    Args:
        sentences: List of sentences to vectorize/embed.
        method: Vectorization method, either 'tfidf' or 'bert'.

    Returns:
        NumPy array of embeddings.

    Raises:
        ValueError: If an unsupported method name is supplied.
    """
    method = method.lower().strip()
    logger.info(f"Generating embeddings using method: '{method}'")
    if method == "tfidf":
        return get_tfidf_embeddings(sentences)
    if method == "bert":
        return get_bert_embeddings(sentences)
    raise ValueError("Invalid embedding method. Use 'tfidf' or 'bert'.")


def compute_consecutive_similarities(embeddings: np.ndarray) -> List[Optional[float]]:
    """Compute cosine similarity between consecutive sentence vectors.

    Args:
        embeddings: NumPy array of sentence embeddings.

    Returns:
        A list of cosine similarities. The first sentence returns None (no predecessor).
        Subsequent elements are floats in [-1.0, 1.0].
    """
    if len(embeddings) == 0:
        return []
    if len(embeddings) == 1:
        return [None]

    logger.debug("Computing consecutive similarity scores...")
    similarities: List[Optional[float]] = [None]
    for i in range(1, len(embeddings)):
        v1 = embeddings[i - 1]
        v2 = embeddings[i]

        # Protect against zero-magnitude vectors to prevent NaN outputs
        norm_v1 = np.linalg.norm(v1)
        norm_v2 = np.linalg.norm(v2)
        if norm_v1 == 0.0 or norm_v2 == 0.0:
            logger.warning(f"Detected zero-magnitude vector at index {i-1 if norm_v1 == 0.0 else i}. Coherence set to 0.0")
            sim = 0.0
        else:
            sim = 1.0 - cosine(v1, v2)

        similarities.append(float(sim))
    return similarities


def _token_count(sentence: str) -> int:
    """Count the number of word tokens in a sentence.

    Used for length weighting of coherence transitions.

    Args:
        sentence: The text to evaluate.

    Returns:
        The token count (minimum of 1).
    """
    return max(1, len(re.findall(r"\b\w+\b", sentence)))


def evaluate_coherence(
    sentences: List[str],
    similarities: List[Optional[float]],
    threshold: float = config.DEFAULT_THRESHOLD,
) -> Tuple[List[SentenceScore], float, int, float]:
    """Flag low-coherence transitions and compute overall weighted averages.

    Computes length-weighted similarity scores where transitions between longer
    sentences are weighted more heavily, normalizing final scores to 0-100.

    Args:
        sentences: List of sentences.
        similarities: Cosine similarities matching sentences (first must be None).
        threshold: The similarity value below which a transition is flagged.

    Returns:
        A tuple containing:
        - List of SentenceScore objects.
        - Average weighted similarity (float).
        - Normalized coherence score (0 to 100) (int).
        - Percentage of transitions meeting or exceeding the threshold (float).
    """
    logger.info(f"Evaluating coherence with similarity threshold: {threshold}")
    scored: List[SentenceScore] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for idx, (sentence, sim) in enumerate(zip(sentences, similarities)):
        if sim is None:
            scored.append(
                SentenceScore(
                    sentence=sentence,
                    similarity_with_previous=None,
                    is_low_coherence=False,
                )
            )
            continue

        prev_sentence = sentences[idx - 1]
        # Length weight of transition is the mean tokens of the sentence pair
        pair_weight = (_token_count(prev_sentence) + _token_count(sentence)) / 2.0
        weighted_sum += sim * pair_weight
        total_weight += pair_weight

        scored.append(
            SentenceScore(
                sentence=sentence,
                similarity_with_previous=sim,
                is_low_coherence=sim < threshold,
            )
        )

    avg_similarity = (weighted_sum / total_weight) if total_weight > 0 else 0.0
    # Map [-1.0, 1.0] -> [0, 100]
    normalized_score = int(round(((avg_similarity + 1) / 2) * 100))
    normalized_score = max(0, min(100, normalized_score))

    valid_sims = [s for s in similarities if s is not None]
    if valid_sims:
        threshold_pass_pct = 100.0 * sum(1 for s in valid_sims if s >= threshold) / len(valid_sims)
    else:
        threshold_pass_pct = 0.0

    logger.info(
        f"Coherence Evaluation Complete. Avg Similarity: {avg_similarity:.4f}, "
        f"Score: {normalized_score}/100, Pass Threshold Pct: {threshold_pass_pct:.1f}%"
    )
    return scored, avg_similarity, normalized_score, threshold_pass_pct


def write_results_to_file(
    output_path: str,
    sentence_scores: List[SentenceScore],
    avg_similarity: float,
    normalized_score: int,
    threshold: float,
    method: str,
    threshold_pass_pct: Optional[float] = None,
) -> None:
    """Save the final essay coherence report to a text file.

    Args:
        output_path: Target path for the report file.
        sentence_scores: Processed SentenceScore results.
        avg_similarity: Computed overall average similarity.
        normalized_score: Computed overall normalized coherence score.
        threshold: The threshold parameter used.
        method: The embedding extraction method used.
        threshold_pass_pct: Percentage of transitions matching the threshold.
    """
    logger.info(f"Writing report output to: {output_path}")
    lines: List[str] = []
    lines.append("Essay Coherence Checker Report")
    lines.append("=" * 35)
    lines.append(f"Method: {method}")
    lines.append(f"Threshold: {threshold}")
    lines.append("")

    for i, item in enumerate(sentence_scores, start=1):
        if item.similarity_with_previous is None:
            sim_text = "N/A"
            flag = ""
        else:
            sim_text = f"{item.similarity_with_previous:.4f}"
            flag = " [LOW COHERENCE]" if item.is_low_coherence else ""

        lines.append(f"Sentence {i}: {item.sentence}")
        lines.append(f"Similarity with previous: {sim_text}{flag}")
        lines.append("")

    lines.append(f"Average Similarity: {avg_similarity:.4f}")
    lines.append(f"Coherence Score: {normalized_score}/100")
    if threshold_pass_pct is not None:
        lines.append(
            f"Transitions at/above threshold ({threshold}): {threshold_pass_pct:.1f}%"
        )

    try:
        Path(output_path).write_text("\n".join(lines), encoding="utf-8")
        logger.info(f"Report file successfully written to: {Path(output_path).resolve()}")
    except Exception as exc:
        logger.error(f"Failed to write report file to {output_path}: {exc}")
        raise exc
