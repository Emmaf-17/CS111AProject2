import os
from tiny_lm import strip_boilerplate

os.makedirs("data", exist_ok=True)

for book_id in (11, 84):
    with open(f"raw_{book_id}.txt", encoding="utf-8-sig") as f:
        text = strip_boilerplate(f.read())

    with open(f"data/{book_id}.txt", "w", encoding="utf-8") as f:
        f.write(text)

    print(f"Book {book_id}: {len(text)} characters")
    print("  First Line:", text.strip().splitlines()[0][:80] if text.strip() else "(empty)")