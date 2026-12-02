"""Tests for Project 2, CS 111A: A Tiny Language Model.

Run them in PyCharm, or in the terminal with:

    pytest test_tiny_lm.py

None of these tests use the internet. The tests for download_book replace
requests.get with a fake version, so they also never touch the real server.
"""
import os
import random

import pytest
import requests

import tiny_lm
from tiny_lm import (CharTokenizer, NGramModel, Tokenizer, WordTokenizer,
                     download_book, load_book, strip_boilerplate)

# The Small Example from the project document
DROID_TEXT = "the droid ran to the ship and the droid hid"


# ---------------------------------------------------------------------------
# Fakes for download_book (so the tests never use the internet)
# ---------------------------------------------------------------------------

class FakeResponse:
    """Stands in for the response object that requests.get returns."""

    def __init__(self, json_data=None, text="", status_ok=True):
        self.json_data = json_data
        self.text = text
        self.status_ok = status_ok
        self.raise_called = False

    def json(self):
        return self.json_data

    def raise_for_status(self):
        self.raise_called = True
        if not self.status_ok:
            raise requests.HTTPError("404 Not Found")


def install_fake_get(monkeypatch, formats, book_text="the book", status_ok=True):
    """Replace requests.get with a fake. Returns the list of calls made,
    as (url, kwargs, response) tuples."""
    calls = []

    def fake_get(url, **kwargs):
        if "gutendex" in url:
            response = FakeResponse(json_data={"id": 84, "formats": formats},
                                    status_ok=status_ok)
        else:
            response = FakeResponse(text=book_text)
        calls.append((url, kwargs, response))
        return response

    monkeypatch.setattr(requests, "get", fake_get)
    return calls


# ---------------------------------------------------------------------------
# Part 1: download_book, strip_boilerplate, load_book
# ---------------------------------------------------------------------------

def test_download_book_returns_text(monkeypatch):
    install_fake_get(monkeypatch, {"text/plain; charset=us-ascii": "https://example.com/84.txt"},
                     book_text="It was a dark and stormy night.")
    assert download_book(84) == "It was a dark and stormy night."


def test_download_book_uses_gutendex_and_text_plain_url(monkeypatch):
    calls = install_fake_get(monkeypatch, {
        "text/html": "https://example.com/84.html",
        "text/plain; charset=utf-8": "https://example.com/84.txt",
        "application/epub+zip": "https://example.com/84.epub",
    })
    download_book(84)
    urls = [url for url, kwargs, response in calls]
    assert any("gutendex.com/books/84" in url for url in urls)
    assert "https://example.com/84.txt" in urls
    assert "https://example.com/84.html" not in urls


def test_download_book_uses_timeout_and_raise_for_status(monkeypatch):
    calls = install_fake_get(monkeypatch, {"text/plain": "https://example.com/84.txt"})
    download_book(84)
    assert len(calls) == 2
    for url, kwargs, response in calls:
        assert kwargs.get("timeout") == 10
        assert response.raise_called


def test_download_book_no_plain_text_raises_value_error(monkeypatch):
    install_fake_get(monkeypatch, {"text/html": "https://example.com/84.html"})
    with pytest.raises(ValueError):
        download_book(84)


def test_download_book_bad_status_raises(monkeypatch):
    install_fake_get(monkeypatch, {"text/plain": "https://example.com/84.txt"}, status_ok=False)
    with pytest.raises(requests.HTTPError):
        download_book(84)


GUTENBERG_TEXT = (
    "The Project Gutenberg eBook of A Test Book\n"
    "license stuff\n"
    "*** START OF THE PROJECT GUTENBERG EBOOK A TEST BOOK ***\n"
    "Chapter 1\n"
    "The droid ran.\n"
    "*** END OF THE PROJECT GUTENBERG EBOOK A TEST BOOK ***\n"
    "more license stuff\n"
)


def test_strip_boilerplate_keeps_only_the_book():
    result = strip_boilerplate(GUTENBERG_TEXT)
    assert "Chapter 1" in result
    assert "The droid ran." in result
    assert "license" not in result
    assert "START OF" not in result
    assert "END OF" not in result


def test_strip_boilerplate_missing_marker_returns_text_unchanged():
    no_end = "*** START OF THE BOOK ***\nChapter 1\n"
    assert strip_boilerplate(no_end) == no_end
    assert strip_boilerplate("Just a book.\n") == "Just a book.\n"


def test_load_book_reads_saved_file_without_downloading(tmp_path, monkeypatch):
    def no_download(book_id):
        raise AssertionError("load_book downloaded a book that was already saved")

    monkeypatch.setattr(tiny_lm, "download_book", no_download)
    with open(os.path.join(tmp_path, "84.txt"), "w", encoding="utf-8") as file:
        file.write("saved text")
    assert load_book(84, str(tmp_path)) == "saved text"


def test_load_book_downloads_strips_and_saves(tmp_path, monkeypatch):
    monkeypatch.setattr(tiny_lm, "download_book", lambda book_id: GUTENBERG_TEXT)
    folder = os.path.join(tmp_path, "new_folder")
    text = load_book(84, folder)
    assert "The droid ran." in text
    assert "license" not in text
    with open(os.path.join(folder, "84.txt"), encoding="utf-8") as file:
        assert file.read() == text


def test_load_book_second_call_uses_saved_file(tmp_path, monkeypatch):
    calls = []

    def counting_download(book_id):
        calls.append(book_id)
        return GUTENBERG_TEXT

    monkeypatch.setattr(tiny_lm, "download_book", counting_download)
    first = load_book(84, str(tmp_path))
    second = load_book(84, str(tmp_path))
    assert first == second
    assert calls == [84]


# ---------------------------------------------------------------------------
# Part 2: Tokenizers
# ---------------------------------------------------------------------------

def test_tokenizer_is_abstract():
    with pytest.raises(TypeError):
        Tokenizer()


def test_tokenizer_subclasses():
    assert issubclass(WordTokenizer, Tokenizer)
    assert issubclass(CharTokenizer, Tokenizer)
    assert isinstance(WordTokenizer(), Tokenizer)
    assert isinstance(CharTokenizer(), Tokenizer)


def test_word_tokenize_example():
    assert WordTokenizer().tokenize("The droid  ran.\nIt hid.") == ["The", "droid", "ran.", "It", "hid."]


def test_word_tokenize_keeps_case_and_punctuation():
    assert WordTokenizer().tokenize('"Yes," she said.') == ['"Yes,"', "she", "said."]


def test_word_join():
    assert WordTokenizer().join(["The", "droid", "ran."]) == "The droid ran."


def test_word_str():
    assert str(WordTokenizer()) == "word"


def test_char_tokenize_example():
    assert CharTokenizer().tokenize("ran.\nIt") == ["r", "a", "n", ".", " ", "I", "t"]


def test_char_tokenize_collapses_whitespace():
    assert CharTokenizer().tokenize("a \t\n\n b") == ["a", " ", "b"]


def test_char_join():
    assert CharTokenizer().join(["h", "i", " ", "R", "2"]) == "hi R2"


def test_char_str():
    assert str(CharTokenizer()) == "character"


# ---------------------------------------------------------------------------
# Part 3: NGramModel: __init__, train, next_token_counts
# ---------------------------------------------------------------------------

def test_init_stores_values():
    tokenizer = WordTokenizer()
    model = NGramModel(3, tokenizer)
    assert model.n == 3
    assert model.tokenizer is tokenizer
    assert model.counts == {}


def test_init_rejects_small_n():
    with pytest.raises(ValueError):
        NGramModel(0, WordTokenizer())
    with pytest.raises(ValueError):
        NGramModel(-2, WordTokenizer())


def test_train_small_example():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    assert model.counts == {
        ("the",): {"droid": 2, "ship": 1},
        ("droid",): {"ran": 1, "hid": 1},
        ("ran",): {"to": 1},
        ("to",): {"the": 1},
        ("ship",): {"and": 1},
        ("and",): {"the": 1},
    }


def test_train_number_of_pairs():
    # 10 tokens: n - 1 tokens of context leaves 10 - (n - 1) pairs
    for n in [1, 2, 3, 4]:
        model = NGramModel(n, WordTokenizer())
        model.train(DROID_TEXT)
        pairs = sum(sum(next_counts.values()) for next_counts in model.counts.values())
        assert pairs == 10 - (n - 1)


def test_train_n_equals_1():
    model = NGramModel(1, WordTokenizer())
    model.train("a b a")
    assert model.counts == {(): {"a": 2, "b": 1}}


def test_train_n_equals_3():
    model = NGramModel(3, WordTokenizer())
    model.train(DROID_TEXT)
    assert model.counts[("the", "droid")] == {"ran": 1, "hid": 1}
    assert model.counts[("to", "the")] == {"ship": 1}
    assert ("droid", "hid") not in model.counts


def test_train_twice_adds_counts():
    model = NGramModel(2, WordTokenizer())
    model.train("the droid ran")
    model.train("the droid hid")
    assert model.counts[("the",)] == {"droid": 2}
    assert model.counts[("droid",)] == {"ran": 1, "hid": 1}
    # No pair crosses from the end of one text to the start of the next
    assert ("ran",) not in model.counts


def test_train_with_char_tokenizer():
    model = NGramModel(3, CharTokenizer())
    model.train("banana")
    assert model.counts == {("b", "a"): {"n": 1}, ("a", "n"): {"a": 2}, ("n", "a"): {"n": 1}}


def test_next_token_counts():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    assert model.next_token_counts(("the",)) == {"droid": 2, "ship": 1}


def test_next_token_counts_unseen_and_dead_end():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    assert model.next_token_counts(("hid",)) == {}
    assert model.next_token_counts(("wookiee",)) == {}


# ---------------------------------------------------------------------------
# Part 3: NGramModel: next_token, top_next_tokens, generate, __str__
# ---------------------------------------------------------------------------

def test_next_token_only_choice():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    assert model.next_token(("ran",), random.Random(111)) == "to"


def test_next_token_dead_end_returns_none():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    assert model.next_token(("hid",), random.Random(111)) is None
    assert model.next_token(("wookiee",), random.Random(111)) is None
    assert model.next_token(("ran",), random.Random(111)) is not None


def test_next_token_weighted_by_count():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    rng = random.Random(111)
    picks = [model.next_token(("the",), rng) for i in range(3000)]
    assert set(picks) == {"droid", "ship"}
    # "droid" has probability 2/3, so it should be picked about 2000 times
    assert 1800 < picks.count("droid") < 2200


def test_next_token_same_seed_same_result():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    first = [model.next_token(("the",), random.Random(5)) for i in range(5)]
    second = [model.next_token(("the",), random.Random(5)) for i in range(5)]
    assert first == second
    assert set(first) <= {"droid", "ship"}


def test_top_next_tokens():
    model = NGramModel(2, WordTokenizer())
    model.train("the droid the droid the droid the ship the ship the jedi")
    assert model.top_next_tokens(("the",), 2) == ["droid", "ship"]
    assert model.top_next_tokens(("the",), 10) == ["droid", "ship", "jedi"]
    assert model.top_next_tokens(("wookiee",), 3) == []


def test_generate_follows_the_training_text():
    # Every context has exactly one next token, so the output must be
    # a stretch of the training text, ending at the dead end "e".
    model = NGramModel(2, WordTokenizer())
    model.train("a b c d e")
    text = model.generate(100, random.Random(111))
    assert text in ["a b c d e", "b c d e", "c d e", "d e"]


def test_generate_stops_at_num_tokens():
    model = NGramModel(2, WordTokenizer())
    model.train("a b a b a b a b a b a b")
    text = model.generate(5, random.Random(111))
    assert len(text.split()) == 5
    assert text in ["a b a b a", "b a b a b"]


def test_generate_only_uses_seen_pairs():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    for seed in range(20):
        tokens = model.generate(12, random.Random(seed)).split()
        assert 1 <= len(tokens) <= 12
        for i in range(len(tokens) - 1):
            assert tokens[i + 1] in model.counts[(tokens[i],)]


def test_generate_n_equals_1():
    model = NGramModel(1, WordTokenizer())
    model.train(DROID_TEXT)
    tokens = model.generate(20, random.Random(111)).split()
    assert len(tokens) == 20
    assert set(tokens) <= set(DROID_TEXT.split())


def test_generate_n_equals_3():
    model = NGramModel(3, WordTokenizer())
    model.train(DROID_TEXT)
    for seed in range(20):
        tokens = model.generate(8, random.Random(seed)).split()
        assert 2 <= len(tokens) <= 8
        for i in range(2, len(tokens)):
            assert tokens[i] in model.counts[(tokens[i - 2], tokens[i - 1])]


def test_generate_with_char_tokenizer():
    model = NGramModel(3, CharTokenizer())
    model.train("abcabcabcabc")
    text = model.generate(7, random.Random(111))
    assert len(text) == 7
    assert text in ["abcabca", "bcabcab", "cabcabc"]


def test_generate_same_seed_same_text():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    text = model.generate(10, random.Random(111))
    assert isinstance(text, str) and text != ""
    assert text == model.generate(10, random.Random(111))


def test_str():
    model = NGramModel(2, WordTokenizer())
    model.train(DROID_TEXT)
    assert str(model) == "2-gram word model with 6 contexts"
    char_model = NGramModel(3, CharTokenizer())
    char_model.train("banana")
    assert str(char_model) == "3-gram character model with 3 contexts"
