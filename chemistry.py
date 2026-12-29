"""Formula parser and UCI-compatible descriptors, using only Python."""
import json
import math
import re
from pathlib import Path

TABLE = json.loads(Path(__file__).with_name("elements.json").read_text())
ELEMENTS = TABLE["elements"]
FEATURES = TABLE["features"]
TOKEN = re.compile(r"[A-Z][a-z]?|[()]|[0-9]+(?:\.[0-9]+)?")
SUBS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def parse(formula, *, number=float):
    if not isinstance(formula, str) or not 1 <= len(formula) <= 256:
        raise ValueError("Expected a formula of 1–256 characters")
    text = formula.translate(SUBS)
    tokens = TOKEN.findall(text)
    if "".join(tokens) != text:
        raise ValueError("Use element symbols, decimal amounts and parentheses only")
    stack = [{}]
    i = 0
    while i < len(tokens):
        token = tokens[i]
        i += 1
        if token == "(":
            if len(stack) > 12:
                raise ValueError("Too many nested groups")
            stack.append({})
            continue
        if token == ")":
            if len(stack) == 1 or not stack[-1]:
                raise ValueError("Empty or unmatched group")
            group = stack.pop()
        elif token in ELEMENTS:
            group = {token: number(1)}
        else:
            raise ValueError(f"Unsupported element or misplaced number: {token}")
        mult = number(1)
        if i < len(tokens) and tokens[i][0].isdigit():
            mult = number(tokens[i])
            i += 1
        for symbol, amount in group.items():
            total = stack[-1].get(symbol, 0) + mult * amount
            if not 1e-12 <= mult * amount <= total <= 1e9:
                raise ValueError("Amount outside supported range")
            stack[-1][symbol] = total
    if len(stack) != 1:
        raise ValueError("Unclosed group")
    return stack[0]


def entropy(values):
    total = sum(values)
    return -sum((x / total) * math.log(x / total) for x in values)


def vector(amounts):
    symbols = sorted(amounts)
    n = len(symbols)
    total = sum(amounts.values())
    weights = [amounts[s] / total for s in symbols]
    result = [n]
    for v in zip(*(ELEMENTS[s] for s in symbols)):
        wv = [a*b for a, b in zip(weights, v)]
        avg, weighted = sum(v)/n, sum(wv)
        logs = list(map(math.log, v))
        result.extend([avg, weighted, math.exp(sum(logs)/n),
                       math.exp(sum(a*b for a, b in zip(weights, logs))),
                       entropy(v), entropy(wv), max(v)-min(v), max(wv)-min(wv),
                       math.sqrt(sum((x-avg)**2 for x in v)/n),
                       math.sqrt(sum(w*(x-weighted)**2 for w, x in zip(weights, v)))])
    return result
