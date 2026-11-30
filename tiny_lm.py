"""Project 2, CS 111A: A Tiny Language Model.

Write your name here."""
#Emma Farfan

import os
import random

import os
import random
from abc import ABC, abstractmethod
from collections import Counter
import requests

GUTENDEX_URL = "https://gutendex.com/books/"
DATA_FOLDER = "data"
OUTPUT_FOLDER = "output"

# TODO: Choose your two books: (Project Gutenberg ID, title)
BOOK_A = (11, "Alice's Adventures in Wonderland")
BOOK_B = (84, "Frankenstein; or, The modern Prometheus")

# Every function, class, and method needs a docstring.
# You may add helper functions and methods, but do not change the names or
# parameters below: the tests in test_tiny_lm.py call them.


# ---------------------------------------------------------------------------
# Part 1: Getting the book
# ---------------------------------------------------------------------------

def download_book(book_id):
    """Download a book from the Gutendex website.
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
        text_url = f"https://gutendex.com/books/{book_id}"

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
    """Load a book from the Gutendex website.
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
    with open(path, encoding="utf-8") as f:
        f.write(text)
    return text


# ---------------------------------------------------------------------------
# Part 2: Tokenizers
# ---------------------------------------------------------------------------

class Tokenizer:
    # TODO: make this an abstract base class

    def tokenize(self, text):
        # TODO
        pass

    def join(self, tokens):
        # TODO
        pass


class WordTokenizer(Tokenizer):
    # TODO: tokenize, join, and __str__
    pass


class CharTokenizer(Tokenizer):
    # TODO: tokenize, join, and __str__
    pass


# ---------------------------------------------------------------------------
# Part 3: The model
# ---------------------------------------------------------------------------

class NGramModel:

    def __init__(self, n, tokenizer):
        # TODO
        pass

    def train(self, text):
        # TODO
        pass

    def next_token_counts(self, context):
        # TODO
        pass

    def next_token(self, context, rng):
        # TODO
        pass

    def top_next_tokens(self, context, k):
        # TODO
        pass

    def generate(self, num_tokens, rng):
        # TODO
        pass

    def __str__(self):
        # TODO
        pass


# ---------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------

def main():
    rng = random.Random(111)
    # TODO: load both books, build the models, and print and save the report
    # to output/report.txt


if __name__ == "__main__":
    main()
