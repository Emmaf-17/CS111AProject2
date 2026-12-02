"""Project 2, CS 111A: A Tiny Language Model.

Write your name here."""
#Emma Farfan

import os
import random
from abc import ABC, abstractmethod
from collections import Counter
import requests
import re

GUTENDEX_URL = "https://gutendex.com/books/"
DATA_FOLDER = "data"
OUTPUT_FOLDER = "output"

BOOK_A = (11, "Alice's Adventures in Wonderland")
BOOK_B = (84, "Frankenstein; or, The modern Prometheus")

# Every function, class, and method needs a docstring.
# You may add helper functions and methods, but do not change the names or
# parameters below: the tests in test_tiny_lm.py call them.


# ---------------------------------------------------------------------------
# Part 1: Getting the book
# ---------------------------------------------------------------------------

def download_book(book_id):
    """Download a book from the Gutandex.
    Args:
        book_id (int): The book id to download.
    Returns:
        The full text of the downloaded book as a string."""
    response = requests.get(f"{GUTENDEX_URL}{book_id}", timeout=30)
    response.raise_for_status()
    formats = response.json().get("formats", {})

    text_url = None
    for mime_type, url in formats.items():
        if mime_type.startswith("text/plain") and not url.endswith(".zip"):
            text_url = url
            break
    if text_url is None:
        text_url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"

    text_response = requests.get(text_url, timeout=60)
    text_response.raise_for_status()
    return text_response.content.decode("utf-8", errors="replace")


def strip_boilerplate(text):
    """Remove the Project Gutenberg license header and footer from a text.

        Args:
            text: The raw text of a Gutenberg book.

        Returns:
            The text between the START and END marker lines, stripped of
            surrounding whitespace.
        """
    start = re.search(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    if start:
        text = text[start.end():]
    end = re.search(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
    if end:
        text = text[:end.start()]
    return text.strip()


def load_book(book_id, folder):
    """Load a book from the cache, download if needed.
    Args:
        book_id (int): The book id to load.
        folder (str): The folder to load the book from.
    Returns:
        The cleaned text of the loaded book as a string.
    """
    path = os.path.join(folder, f"{book_id}.txt")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()

    text = strip_boilerplate(download_book(book_id))
    os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------------------
# Part 2: Tokenizers
# ---------------------------------------------------------------------------

class Tokenizer(ABC):
    """Abstract base class for tokenizers that split text into tokens."""

    @abstractmethod
    def tokenize(self, text):
        """Split text into tokens.
        Args:
            text (str): The text to be tokenized.
        Returns:
            a list of tokens."""

    @abstractmethod
    def join(self, tokens):
        """Join a list of tokens into a single string.
        Args:
            tokens (list): A list of tokens.
        Returns:
            Recontructed string."""


class WordTokenizer(Tokenizer):
    """Tokenizer thats reads words and punctuation as tokens."""
    #A word can contain an apostrophe
    apostrophe = re.compile(r"\w+(?:['\u2019]\w+)*|[^\w\s]")
    #puntuation that's attached to left token
    space_before = {".",",",";",":","!","?",")","]","}"}
    #punctuation attached to the right
    space_after = {"(","[","{"}

    def tokenize(self, text):
        """split text into words and punctuation as tokens.
        Args:
            text (str): The string to be tokenized
        Returns:
            list of work and punctuation tokens."""
        return self.apostrophe.findall(text)

    def join(self, tokens):
        """joins tokens with spaces while attaching punctuation.
        Args:
            tokens (list): A list of words and punc tokens.
        Returns:
            recructed string."""
        pieces = []
        previous = None
        for token in tokens:
            if previous is not None and token not in self.space_before \
                    and previous not in self.space_after:
                pieces.append(" ")
            pieces.append(token)
            previous = token
        return "".join(pieces)

    def __str__(self):
        """Return a readable representation of the tokenizer.
        Returns:
            The string 'Word Tokenizer'"""
        return "Word Tokenizer"

class CharTokenizer(Tokenizer):
    """tokenizer that reads each character as a token."""
    def tokenize(self, text):
        """split text into single charachters
        Args:
            text (str): The string to be tokenized.
        Returns:
            a list of tokens that is a charachter."""
        return list(text)

    def join(self, tokens):
        """joins tokens with spaces while attaching punctuation.
        Args:
            tokens (list): A list of tokens.
        Returns:
            the concatenated string of tokens."""
        return "".join(tokens)

    def __str__(self):
        """Return a readable representation of the tokenizer.
        Returns:
            the string 'Char Tokenizer'"""
        return "Char Tokenizer"


# ---------------------------------------------------------------------------
# Part 3: The model
# ---------------------------------------------------------------------------

class NGramModel:
    """An n-gram model that predicts the next token from context."""

    def __init__(self, n, tokenizer):
        """Initialize the n-gram model.
        Args:
            n (int): number of tokens in each context.
            tokenizer (Tokenizer): Tokenizer that splits text into tokens.
        Raises:
            ValueError: If n is not a positive integer."""
        if n < 1:
            raise ValueError("n must be a positive integer.")
        self.n = n
        self.tokenizer = tokenizer
        self.counts = {} #maps a context of tuple to a counter of next tokens

    def train(self, text):
        """Count every n-token context and the token that follows it.
        Args:
            text (str): The text to be tokenized."""
        tokens = self.tokenizer.tokenize(text)
        for i in range(len(tokens) - self.n):
            context = tuple(tokens[i:i + self.n])
            next_token = tokens[i + self.n]
            self.counts.setdefault(context, Counter())[next_token] += 1

    def next_token_counts(self, context):
        """return how often each token followed the given context.
        Args:
            context (str): sequence of n tokens.
        Returns:
            a dictionary mapping each token to how often it followed the given context."""
        return self.counts.get(tuple(context), Counter())

    def next_token(self, context, rng):
        """Sample a next token in proportion to how often it followed the given context.
        Args:
            context (str): sequence of n tokens.
            rng: random number generator
        Returns:
            returns a token sampled in proportions to its count or None."""
        counts = self.next_token_counts(context)
        if not counts:
            return None
        choices = sorted(counts) #sorting keeps reproducible
        weights = [counts[token] for token in choices]
        return rng.choices(choices, weights=weights, k=1)[0]

    def top_next_tokens(self, context, k):
        """Returns the k most frequent tokens followed the given context.
        Args:
            context (str): sequence of n tokens.
            k (int): number of tokens to return.
        Returns:
            list of tuples of tokens and their count."""
        counts = self.next_token_counts(context)
        ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def generate(self, num_tokens, rng):
        """generate text by repeatedly sampling next tokens.
        Args:
            num_tokens (int): number of tokens to generate.
            rng: random number generator
        Returns:
            generated text as string."""
        if not self.counts:
            return ""
        contexts = sorted(self.counts)
        context = rng.choice(contexts)
        generated = list(context)
        for _ in range(num_tokens):
            next_token = self.next_token(context, rng)
            if next_token is None:
                context = rng.choice(contexts)
                next_token = self.next_token(context, rng)
            generated.append(next_token)
            context = tuple(generated[-self.n:])
        return self.tokenizer.join(generated)

    def __str__(self):
        """describes models setting and size
        Returns:
            an n-string, tokenizer name, and number of contexts."""
        return (f"NGramModel(n={self.n}, tokenizer={self.tokenizer}, contexts={len(self.counts)})")


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def main():
    """Builds models for books, prints report, and save to a file"""
    rng = random.Random(111)
    sections = []

    for book_id, title in (BOOK_A, BOOK_B):
        text = load_book(book_id, DATA_FOLDER)
        sections.append(f"{title} Gutenberg ID: {book_id}")

        #choose ngram sizes to compare
        for tokenizer, n in ((WordTokenizer(), 3), (CharTokenizer(), 6)):
            model = NGramModel(n, tokenizer)
            model.train(text)
            sections.append(str(model))

            context = rng.choice(sorted(model.counts))
            sections.append(f"Top next tokens after {tokenizer.join(list(context))!r}:")

            for tokens, count in model.top_next_tokens(context, 3):
                sections.append(f"   {tokens!r}: {count}")

            sections.append(f"Sample generated text:")
            sections.append(model.generate(50, rng))
            sections.append("")

    report = "\n".join(sections)
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    with open(os.path.join(OUTPUT_FOLDER, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print(report)

if __name__ == "__main__":
    main()
