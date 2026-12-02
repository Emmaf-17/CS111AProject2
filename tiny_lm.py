"""Project 2, CS 111A: A Tiny Language Model.

Write your name here.
"""
import os
import random

import requests

GUTENDEX_URL = "https://gutendex.com/books/"
DATA_FOLDER = "data"
OUTPUT_FOLDER = "output"

# TODO: Choose your two books: (Project Gutenberg ID, title)
BOOK_A = (0, "Title of Book A")
BOOK_B = (0, "Title of Book B")

# Every function, class, and method needs a docstring.
# You may add helper functions and methods, but do not change the names or
# parameters below: the tests in test_tiny_lm.py call them.


# ---------------------------------------------------------------------------
# Part 1: Getting the book
# ---------------------------------------------------------------------------

def download_book(book_id):
    # TODO
    pass


def strip_boilerplate(text):
    # TODO
    pass


def load_book(book_id, folder):
    # TODO
    pass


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
