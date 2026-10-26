import math
import os
import string

def read_data(filepath):
    """Reads a labeled data file where each line is
    ’label<TAB>message’. Returns two parallel lists:
    labels and messages."""
    labels = []
    messages = []
    # Your code here!
    return labels, messages
def tokenize(text):
    """Returns a list of lowercase word tokens from text,
    with punctuation removed."""
    # Your code here!
    pass
def build_word_counts(messages):
    """Returns a dict mapping each word to how many times
    it appears across all messages in the list."""
    # Your code here!
    pass
def train(labels, messages):
    """Takes parallel lists of labels and messages and
    returns a model: a dictionary with the keys
    "spam_counts", "ham_counts", "spam_total", "ham_total",
    "vocab_size", "prior_spam", and "prior_ham"."""
    # Your code here!
    pass
def word_log_prob(word, counts, total_words, vocab_size):
    """Returns the Laplace-smoothed log-probability of word,
    given one category’s word counts and total word count,
    and the vocabulary size of the whole training set."""
    # Your code here!
    pass
def classify(message, model):
    """Returns "spam" or "ham", whichever category gives
    message the higher score under model."""
    # Your code here!
    pass
def evaluate(labels, messages, model):
    """Classifies every message and compares it with its
    true label. Returns a tuple of three numbers: overall
    accuracy, spam accuracy, and ham accuracy."""
    # Your code here!
    pass
def main():
    train_labels, train_messages = read_data(
       os.path.join("data", "train.txt"))
    test_labels, test_messages = read_data(
       os.path.join("data", "test.txt"))
    model = train(train_labels, train_messages)
    overall, spam_acc, ham_acc = evaluate(
       test_labels, test_messages, model)
    # Your reporting code goes here!
if __name__ == "__main__":
    main()
