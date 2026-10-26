# CS111AProject2

# Data

This repository starts with no data. Your program downloads two books of your choice from Project Gutenberg, using the Gutendex API (https://gutendex.com, no API key needed), and saves each one in the `data` folder as `<book_id>.txt`, with the Project Gutenberg license text removed. The saved files are UTF-8, so open them with `encoding="utf-8"`.

Download each book once. After that, your program should read the saved file instead of downloading again. Commit your two saved book files with your code.

## Source

Project Gutenberg, (https://www.gutenberg.org)[https://www.gutenberg.org]. The books listed in the project description are in the public domain in the United States.

Gutendex, https://gutendex.com: a JSON web API for Project Gutenberg's catalog.

# Files

- `tiny_lm.py`: your code goes here.
- `test_tiny_lm.py`: tests for your functions and classes. Run them with `pytest test_tiny_lm.py`. They do not use the internet.
- `reflection.md`: your answers to the reflection questions.

# Project Description

Please see the full project description on Canvas.
