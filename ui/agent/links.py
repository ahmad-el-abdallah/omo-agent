"""Keep .onion addresses whole in the model's own text.

A small model often shortens a 56-character address when it writes it out ("abcdefgh.....xyz.onion"). The whole address is in the
search result it just read, so a shortened one is put back from there when exactly one address in this conversation fits. Display
text only: nothing is fetched or run because of it, and an ambiguous or unknown one is left as the model wrote it."""
import re

HOST = re.compile(r"\b[a-z2-7]{16,56}\.onion\b", re.I)
SHORT = re.compile(r"\b([a-z2-7]{2,})(?:\.{2,}|…)([a-z2-7]{2,})\.onion\b", re.I)


def hosts(messages):
    """every .onion host named in the tool results of this conversation"""
    found = set()
    for m in messages:
        if m.get("role") == "tool":
            found.update(h.lower() for h in HOST.findall(m.get("content") or ""))
    return found


def expand(text, messages):
    """`text` with each shortened .onion address replaced by the one whole address it can only be (unchanged when none or several fit)"""
    if not isinstance(text, str) or not SHORT.search(text):
        return text
    known = hosts(messages)
    if not known:
        return text

    def whole(m):
        head, tail = m.group(1).lower(), m.group(2).lower()
        fits = [h for h in known if len(h) > len(head) + len(tail) + 6 and h.startswith(head) and h[:-6].endswith(tail)]
        return fits[0] if len(fits) == 1 else m.group(0)
    return SHORT.sub(whole, text)
