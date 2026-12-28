"""Normalise questions and SQL so near-copies can be detected across datasets."""
import re


def question(text):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def skeleton(sql):
    """SQL with literals, aliases and layout removed."""
    s = sql.lower().rstrip("; \n")
    s = re.sub(r"'[^']*'", "?", s)
    s = re.sub(r"\b\d+(\.\d+)?\b", "?", s)
    s = re.sub(r"\bas\s+[a-z_]\w*", "", s)
    s = re.sub(r"\b[a-z]\w{0,2}\.", "", s)
    s = re.sub(r"\b(from|join)\s+(\w+)\s+(?!on\b|where\b|group\b|order\b|join\b|left\b|limit\b)[a-z]\w{0,2}\b", r"\1 \2", s)
    return " ".join(s.split())
