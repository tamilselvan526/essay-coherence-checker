"""
Essay Coherence Checker - Command Line Interface (CLI)

Performs sentence coherence checks on text inputs from files or keyboard entry.
Uses TF-IDF or BERT models to measure semantic transition scores.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import config
from utils import (
    build_embeddings,
    compute_consecutive_similarities,
    evaluate_coherence,
    read_text_from_file,
    split_into_sentences,
    write_results_to_file,
)

# Setup Console Color Codes
RED = "\033[91m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BLUE = "\033[94m"
RESET = "\033[0m"


def configure_logging(verbose: bool) -> None:
    """Initialize system-wide logging level and formatting rules.

    Args:
        verbose: If True, sets logging level to DEBUG. Otherwise, sets it to WARNING.
    """
    log_level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format=config.LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stderr)],
    )


def get_input_text(file_path: str | None) -> str:
    """Retrieve text payload from standard input or a local file.

    Args:
        file_path: Path to the target text file. If None, queries stdin.

    Returns:
        The text payload as a string.
    """
    if file_path:
        return read_text_from_file(file_path)

    print("Paste your essay or paragraph. Press Enter twice to finish evaluation:\n")
    lines = []
    while True:
        try:
            line = input()
            if line.strip() == "" and lines:
                break
            lines.append(line)
        except KeyboardInterrupt:
            print("\nOperation cancelled by user.")
            sys.exit(0)

    return "\n".join(lines).strip()


def print_report(
    sentence_scores: list,
    avg_similarity: float,
    normalized_score: int,
    threshold_pass_pct: float,
    threshold: float,
) -> None:
    """Format and print analysis metrics to the terminal output.

    Args:
        sentence_scores: Processed SentenceScore results.
        avg_similarity: Raw length-weighted average cosine similarity.
        normalized_score: Coherence score scaled from 0 to 100.
        threshold_pass_pct: Transitions that scored at or above the threshold.
        threshold: The threshold parameter used.
    """
    print("\n" + "=" * 45)
    print("        SENTENCE-LEVEL COHERENCE ANALYSIS")
    print("=" * 45)

    for i, item in enumerate(sentence_scores, start=1):
        if item.similarity_with_previous is None:
            sim_text = "N/A (first sentence)"
            print(f"{i:2d}. {item.sentence}")
            print(f"    Similarity with previous: {sim_text}")
        else:
            sim_text = f"{item.similarity_with_previous:.4f}"
            text = f"{i:2d}. {item.sentence}\n    Similarity with previous: {sim_text}"

            if item.is_low_coherence:
                text += f" {RED}[LOW COHERENCE]{RESET}"
                print(text)
            else:
                print(text)
        print("-" * 45)

    print("\n" + "=" * 45)
    print("                 OVERALL RESULT")
    print("=" * 45)
    print(f"Average Similarity:               {BLUE}{avg_similarity:.4f}{RESET}")

    # Color overall coherence score based on values
    if normalized_score >= 70:
        score_color = GREEN
    elif normalized_score >= 50:
        score_color = YELLOW
    else:
        score_color = RED

    print(f"Coherence Score:                  {score_color}{normalized_score}/100{RESET}")
    print(f"Transitions at/above threshold:   {threshold_pass_pct:.1f}% (Threshold: {threshold})")
    print("=" * 45)


def parse_args() -> argparse.Namespace:
    """Define and extract CLI command-line arguments.

    Returns:
        argparse Namespace object.
    """
    parser = argparse.ArgumentParser(
        description="Essay Coherence Checker CLI tool.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--file",
        type=str,
        help="Path to an input text file. If omitted, prompts for paste input in standard input.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=config.DEFAULT_METHOD,
        choices=["tfidf", "bert"],
        help="Feature embedding generation method.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=config.DEFAULT_THRESHOLD,
        help="Minimum similarity score transition threshold.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=config.DEFAULT_OUTPUT_FILE,
        help="Output filepath where the generated evaluation report is saved.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable detailed log tracing outputs in stderr.",
    )
    return parser.parse_args()


def main() -> None:
    """Execute main entry CLI pipeline workflow."""
    args = parse_args()
    configure_logging(args.verbose)

    logger = logging.getLogger("coherence_checker.main")
    logger.info("Initializing coherence checking sequence...")

    try:
        text = get_input_text(args.file)
        if not text:
            print(f"{RED}Error: No input text provided.{RESET}")
            sys.exit(1)

        sentences = split_into_sentences(text)
        if len(sentences) < 2:
            print(f"{YELLOW}Warning: Coherence evaluation requires at least 2 sentences.{RESET}")
            sys.exit(1)

        embeddings = build_embeddings(sentences, method=args.method)
        similarities = compute_consecutive_similarities(embeddings)
        sentence_scores, avg_similarity, normalized_score, threshold_pass_pct = (
            evaluate_coherence(sentences, similarities, threshold=args.threshold)
        )

        print_report(
            sentence_scores=sentence_scores,
            avg_similarity=avg_similarity,
            normalized_score=normalized_score,
            threshold_pass_pct=threshold_pass_pct,
            threshold=args.threshold,
        )

        write_results_to_file(
            output_path=args.output,
            sentence_scores=sentence_scores,
            avg_similarity=avg_similarity,
            normalized_score=normalized_score,
            threshold=args.threshold,
            method=args.method,
            threshold_pass_pct=threshold_pass_pct,
        )

        print(f"\n{GREEN}Success:{RESET} Saved detailed report file to: {Path(args.output).resolve()}")

    except FileNotFoundError as exc:
        print(f"{RED}Error:{RESET} File could not be found. Details: {exc}", file=sys.stderr)
        sys.exit(1)
    except ImportError as exc:
        print(f"{RED}Import Error:{RESET} {exc}\nPlease install missing dependencies.", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        logger.exception("A critical unhandled execution error occurred.")
        print(f"{RED}Critical Failure:{RESET} {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
