"""A restricted Qwen byte-BPE counter for normalized, one-line questions."""

from functools import lru_cache
import json
import re
import unicodedata


# The caller inserts exactly one leading newline and collapses ordinary whitespace.
def pieces(text):
    i = 0
    typ = lambda c: unicodedata.category(c)[0] if c else ""
    while i < len(text):
        j = i
        c = text[j]
        if c == "\n":
            j += 1
        elif m := re.match(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)", text[j:]):
            j += len(m[0])
        elif typ(c) == "L" or (
            typ(c) not in ("L", "N") and j + 1 < len(text) and typ(text[j + 1]) == "L"
        ):
            j += 1
            while j < len(text) and typ(text[j]) == "L":
                j += 1
        elif typ(c) == "N":
            j += 1
        else:
            if c == " ":
                j += 1
            while (
                j < len(text)
                and not text[j].isspace()
                and typ(text[j]) not in ("L", "N")
            ):
                j += 1
            if j == i:
                j += 1
        yield text[i:j]
        i = j


@lru_cache(maxsize=2)
def ranks(folder):
    cfg = json.loads((folder / "tokenizer.json").read_bytes())["model"]
    return {
        tuple(pair if isinstance(pair, list) else pair.split()): i
        for i, pair in enumerate(cfg["merges"])
    }


def content_count(text, folder):
    basic = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    code = {b: chr(b) for b in basic}
    for i, b in enumerate(v for v in range(256) if v not in code):
        code[b] = chr(256 + i)
    merges = ranks(folder)
    length = 0
    for chunk in pieces(text):
        word = [code[b] for b in chunk.encode()]
        while len(word) > 1:
            best = min(zip(word, word[1:]), key=lambda p: merges.get(p, 10**9))
            if best not in merges:
                break
            out = []
            i = 0
            while i < len(word):
                if tuple(word[i : i + 2]) == best:
                    out.append(word[i] + word[i + 1])
                    i += 2
                else:
                    out.append(word[i])
                    i += 1
            word = out
        length += len(word)
    return length
