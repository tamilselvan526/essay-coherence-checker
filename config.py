"""
Configuration settings for the Essay Coherence Checker.
"""

# Default thresholds and parameters
DEFAULT_THRESHOLD = 0.30
DEFAULT_METHOD = "bert"  # Options: 'bert', 'tfidf'

# NLP Model Configuration
BERT_MODEL_NAME = "all-MiniLM-L6-v2"
SPACY_MODEL_NAME = "en_core_web_sm"

# File System Configurations
DEFAULT_OUTPUT_FILE = "output.txt"

# Logging Configurations
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
