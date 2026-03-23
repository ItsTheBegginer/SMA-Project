"""
Text preprocessing utilities for the Fake News Detector.

Tokenization is now handled by the DistilBERT tokenizer from HuggingFace.
This gives us subword tokenization (WordPiece) which handles typos, slang,
and rare words far better than a hand-built word vocabulary.

The LSTM model architecture is completely unchanged — we only swapped the
tokenizer. No transformer weights are loaded or used.
"""

from transformers import DistilBertTokenizerFast

# ─── Constants ────────────────────────────────────────────────────────────────
TOKENIZER_NAME = "distilbert-base-uncased"
MAX_SEQ_LEN    = 200      # pad / truncate to this length
PAD_IDX        = 0        # DistilBERT pad token id

# Vocab size of distilbert-base-uncased tokenizer (fixed, not dataset-dependent)
VOCAB_SIZE = 30_522


# ─── Tokenizer (lazy-loaded singleton) ────────────────────────────────────────
_tokenizer: DistilBertTokenizerFast | None = None

def get_tokenizer() -> DistilBertTokenizerFast:
    """Load tokenizer once and reuse. Downloads ~250 KB on first call."""
    global _tokenizer
    if _tokenizer is None:
        print(f"[tokenizer] Loading {TOKENIZER_NAME} from HuggingFace …")
        _tokenizer = DistilBertTokenizerFast.from_pretrained(TOKENIZER_NAME)
        print(f"[tokenizer] Ready — vocab size: {_tokenizer.vocab_size:,}")
    return _tokenizer


# ─── Encoding ─────────────────────────────────────────────────────────────────
def encode(text: str, tokenizer=None, max_len: int = MAX_SEQ_LEN) -> list[int]:
    """
    Convert raw text → padded integer sequence using DistilBERT tokenizer.

    Args:
        text:      raw input string (no cleaning needed — tokenizer handles it)
        tokenizer: DistilBertTokenizerFast instance (uses singleton if None)
        max_len:   sequence length to pad/truncate to

    Returns:
        list of token ids, length == max_len
    """
    tok = tokenizer or get_tokenizer()
    encoded = tok(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    return encoded["input_ids"]   # already padded to max_len
