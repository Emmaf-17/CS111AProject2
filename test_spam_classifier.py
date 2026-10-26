"""Tests for Project 1: Spam or Ham?

Run them either way:
    python test_spam_classifier.py      (prints PASS or FAIL for each test)
    pytest test_spam_classifier.py      (if you have pytest installed)

"""

import math
import os
import tempfile

from spam_classifier import (read_data, tokenize, build_word_counts,
                             train, word_log_prob, classify, evaluate)


# A small training set: 3 spam messages and 4 ham messages.
TRAIN_LABELS = ["spam", "spam", "spam", "ham", "ham", "ham", "ham"]
TRAIN_MESSAGES = [
    "URGENT! Claim your cash reward today.",
    "Text WIN to 80082 for a free ringtone!",
    "You won cash! Reply now to claim.",
    "Can you pick up milk today?",
    "Running late, I'll text you soon.",
    "Dinner tonight? You're cooking!",
    "Call me when you're free, okay?",
]
SPAM_COUNTS = {"urgent": 1, "claim": 2, "your": 1, "cash": 2, "reward": 1,
               "today": 1, "text": 1, "win": 1, "to": 2, "80082": 1,
               "for": 1, "a": 1, "free": 1, "ringtone": 1, "you": 1,
               "won": 1, "reply": 1, "now": 1}
HAM_COUNTS = {"can": 1, "you": 2, "pick": 1, "up": 1, "milk": 1,
              "today": 1, "running": 1, "late": 1, "ill": 1, "text": 1,
              "soon": 1, "dinner": 1, "tonight": 1, "youre": 2,
              "cooking": 1, "call": 1, "me": 1, "when": 1, "free": 1,
              "okay": 1}
SPAM_TOTAL = 21
HAM_TOTAL = 22
VOCAB_SIZE = 34


def close(a, b):
    """Returns True if two floats are equal up to rounding error."""
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


# ---------- read_data ----------

def test_read_data_reads_labels_and_messages():
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "tiny.txt")
        with open(path, "w", encoding="utf-8") as f:
            f.write("ham\tOk lar... Joking wif u oni...\n")
            f.write("spam\tWin £1000 cash now!\n")
        labels, messages = read_data(path)
    assert labels == ["ham", "spam"], f"got labels {labels}"
    assert messages == ["Ok lar... Joking wif u oni...",
                        "Win £1000 cash now!"], f"got messages {messages}"


def test_read_data_missing_file_returns_empty_lists():
    labels, messages = read_data(os.path.join("no_such_folder",
                                              "no_such_file.txt"))
    assert labels == [] and messages == [], \
        "a missing file should give two empty lists, not a crash"


# ---------- tokenize ----------

def test_tokenize_handout_example():
    result = tokenize("I'm FREE, now!")
    assert result == ["im", "free", "now"], f"got {result}"


def test_tokenize_removes_punctuation_and_lowercases():
    result = tokenize("URGENT! Claim your cash reward today.")
    assert result == ["urgent", "claim", "your", "cash", "reward",
                      "today"], f"got {result}"
    result = tokenize("Running late, I'll text you soon.")
    assert result == ["running", "late", "ill", "text", "you",
                      "soon"], f"got {result}"


def test_tokenize_keeps_digits_and_ignores_extra_spaces():
    result = tokenize("  Call   08452810075   NOW!!  ")
    assert result == ["call", "08452810075", "now"], f"got {result}"


def test_tokenize_empty_and_punctuation_only():
    result = tokenize("")
    assert result == [], f"got {result}"
    result = tokenize("...")
    assert result == [], f"got {result}"


# ---------- build_word_counts ----------

def test_build_word_counts_spam():
    result = build_word_counts(TRAIN_MESSAGES[:3])
    assert result == SPAM_COUNTS, f"got {result}"


def test_build_word_counts_ham():
    result = build_word_counts(TRAIN_MESSAGES[3:])
    assert result == HAM_COUNTS, f"got {result}"


def test_build_word_counts_empty_list():
    result = build_word_counts([])
    assert result == {}, f"got {result}"


# ---------- train ----------

def test_train_has_exactly_the_required_keys():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    expected = {"spam_counts", "ham_counts", "spam_total", "ham_total",
                "vocab_size", "prior_spam", "prior_ham"}
    assert set(model) == expected, f"model keys are {sorted(model)}"


def test_train_counts_and_totals():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    assert model["spam_counts"] == SPAM_COUNTS, \
        f"spam_counts: got {model['spam_counts']}"
    assert model["ham_counts"] == HAM_COUNTS, \
        f"ham_counts: got {model['ham_counts']}"
    assert model["spam_total"] == SPAM_TOTAL, \
        f"spam_total: expected {SPAM_TOTAL}, got {model['spam_total']}"
    assert model["ham_total"] == HAM_TOTAL, \
        f"ham_total: expected {HAM_TOTAL}, got {model['ham_total']}"


def test_train_vocab_size_counts_shared_words_once():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    assert model["vocab_size"] == VOCAB_SIZE, \
        (f"expected {VOCAB_SIZE}, got {model['vocab_size']}; "
         "words in both spam and ham should count once")


def test_train_priors():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    assert close(model["prior_spam"], 3 / 7), \
        f"prior_spam: got {model['prior_spam']}"
    assert close(model["prior_ham"], 4 / 7), \
        f"prior_ham: got {model['prior_ham']}"


# ---------- word_log_prob ----------

def test_word_log_prob_seen_word():
    result = word_log_prob("cash", SPAM_COUNTS, SPAM_TOTAL, VOCAB_SIZE)
    assert close(result, math.log(3 / 55)), f"got {result}"
    result = word_log_prob("you", HAM_COUNTS, HAM_TOTAL, VOCAB_SIZE)
    assert close(result, math.log(3 / 56)), f"got {result}"


def test_word_log_prob_unseen_word_is_smoothed():
    result = word_log_prob("milk", SPAM_COUNTS, SPAM_TOTAL, VOCAB_SIZE)
    assert close(result, math.log(1 / 55)), f"got {result}"


def test_word_log_prob_uses_natural_log():
    result = word_log_prob("claim", SPAM_COUNTS, SPAM_TOTAL, VOCAB_SIZE)
    assert close(result, math.log(3 / 55)), \
        f"got {result}; did you use math.log (natural log)?"


# ---------- classify ----------

def test_classify_spam_message():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    result = classify("Claim your free cash now", model)
    assert result == "spam", f"got {result}"


def test_classify_ham_message():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    result = classify("Can you text me tonight?", model)
    assert result == "ham", f"got {result}"


def test_classify_returns_a_label_string():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    result = classify("Pick up milk tonight", model)
    assert result in ("spam", "ham"), f"got {result}"


# ---------- evaluate ----------

def test_evaluate_returns_three_numbers():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    result = evaluate(["spam", "ham"],
                      ["Claim your free cash now", "Pick up milk tonight"],
                      model)
    assert isinstance(result, tuple) and len(result) == 3, \
        f"evaluate should return a tuple of 3 numbers, got {result}"


def test_evaluate_all_correct():
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    overall, spam_acc, ham_acc = evaluate(
        ["spam", "ham"],
        ["Claim your free cash now", "Pick up milk tonight"], model)
    assert close(overall, 1.0) and close(spam_acc, 1.0) and close(ham_acc, 1.0)


def test_evaluate_partly_correct():
    # "Win a free cash reward" is labeled ham here, but classified as spam.
    model = train(TRAIN_LABELS, TRAIN_MESSAGES)
    overall, spam_acc, ham_acc = evaluate(
        ["spam", "ham", "ham", "ham"],
        ["Claim your free cash now", "Pick up milk tonight",
         "Win a free cash reward", "Can you text me tonight?"], model)
    assert close(overall, 3 / 4), f"overall accuracy: got {overall}"
    assert close(spam_acc, 1.0), f"spam accuracy: got {spam_acc}"
    assert close(ham_acc, 2 / 3), f"ham accuracy: got {ham_acc}"


# ---------- the real dataset ----------

def test_full_dataset_accuracy():
    train_path = os.path.join("data", "train.txt")
    test_path = os.path.join("data", "test.txt")
    train_labels, train_messages = read_data(train_path)
    test_labels, test_messages = read_data(test_path)
    assert len(train_labels) == 4000 and len(test_labels) == 1574, \
        "could not read the full data files in the data/ folder"
    model = train(train_labels, train_messages)
    overall, spam_acc, ham_acc = evaluate(test_labels, test_messages, model)
    assert overall > 0.97, f"overall accuracy is only {overall:.1%}"
    assert spam_acc > 0.94, f"spam accuracy is only {spam_acc:.1%}"
    assert ham_acc > 0.98, f"ham accuracy is only {ham_acc:.1%}"


# ---------- run every test when this file is run directly ----------

if __name__ == "__main__":
    tests = [(name, func) for name, func in list(globals().items())
             if name.startswith("test_") and callable(func)]
    passed = 0
    for name, func in tests:
        try:
            func()
            print(f"PASS  {name}")
            passed += 1
        except AssertionError as error:
            print(f"FAIL  {name}: {error}")
        except Exception as error:
            print(f"ERROR {name}: {type(error).__name__}: {error}")
    print(f"\n{passed} of {len(tests)} tests passed")
