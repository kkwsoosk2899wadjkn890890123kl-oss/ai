import json

class Tokenizer:
    """A simple character-level tokenizer."""

    def __init__(self, corpus=None):
        if corpus:
            self.fit_on_corpus(corpus)

    def fit_on_corpus(self, corpus):
        """Creates the vocabulary from a corpus."""
        # Get all unique characters
        self.chars = sorted(list(set(corpus)))
        self.vocab_size = len(self.chars)

        # Create character-to-integer and integer-to-character mappings
        self.char_to_int = {ch: i for i, ch in enumerate(self.chars)}
        self.int_to_char = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, text):
        """Converts text to a list of token IDs."""
        return [self.char_to_int[char] for char in text]

    def decode(self, token_ids):
        """Converts a list of token IDs to text."""
        return "".join([self.int_to_char[token_id] for token_id in token_ids])

    def save_vocab(self, filepath):
        """Saves the vocabulary to a file."""
        vocab_data = {
            "chars": self.chars,
            "char_to_int": self.char_to_int,
            "int_to_char": self.int_to_char
        }
        with open(filepath, 'w') as f:
            json.dump(vocab_data, f)

    def load_vocab(self, filepath):
        """Loads the vocabulary from a file."""
        with open(filepath, 'r') as f:
            vocab_data = json.load(f)
        self.chars = vocab_data["chars"]
        self.char_to_int = vocab_data["char_to_int"]
        # JSON saves integer keys as strings, so we need to convert them back
        self.int_to_char = {int(k): v for k, v in vocab_data["int_to_char"].items()}
        self.vocab_size = len(self.chars)
