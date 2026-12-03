"""Chat-template normalisation: make a Hugging Face template parseable by the engine.

Why this exists
---------------
`openvino_genai` renders chat templates with **minijinja** (a Rust Jinja), while a
Hugging Face template is written for **Jinja2** (Python). The two differ on one
construct that real templates use: **implicit string concatenation**.

Jinja2 concatenates adjacent literals at the Python level, so this is valid there::

    {{- raise_exception(
        "chat_template: tool_calls[].function.arguments must be a "
        "JSON object (mapping), not a string. Deserialize arguments "
        "before passing to the template."
    ) -}}

minijinja does not concatenate: it reaches the second literal where it expects a
closing parenthesis and refuses the whole template with
`Expected closing parenthesis in call args at row 260, column 29`. Because the
failure is a **parse** error, the entire template becomes unusable, and every
request for that model fails with an opaque HTTP 500, even a plain text prompt
that never touches the offending branch.

Measured on `gemma-4-12b-it` (390-line template, 2 occurrences): the shipped
template fails to render, and joining those 2 literals renders correctly, with
and without tools.

The transformation is semantically identity. In Jinja, two string literals
separated only by whitespace ARE implicit concatenation, so merging them cannot
change what the template means. Literals containing a backslash are left alone
rather than guessed at, so the worst case is "unchanged and reported", never
"silently rewritten".

Applied in two places, from this single implementation:

- `cli.py` after a successful export, so the artefact on disk is engine-ready;
- `serve.py` when a tokenizer is loaded, so a model brought in before this rule
  existed (or by another path) still works instead of failing at request time.
"""

from __future__ import annotations

import re

# Two string literals separated by whitespace only, neither containing a
# backslash. Group 1 and 2 are their contents.
_ADJACENT_LITERALS = re.compile(r'"([^"\\]*)"\s+"([^"\\]*)"')

# A chain of three or more literals needs one pass per join, so iterate. The
# bound is a safety net, not a real limit: a template with that many chained
# literals does not exist.
_MAX_PASSES = 32


def normalize_for_engine(template: str) -> tuple[str, int]:
    """Merge implicitly concatenated string literals into single literals.

    Args:
        template: Chat template source, as shipped by the model author.

    Returns:
        A tuple `(template, joins)` where `joins` is the number of literal pairs
        merged. `joins == 0` means the template was already engine-parseable by
        this criterion and is returned unchanged.

    Examples:
        >>> normalize_for_engine('{{ "a"\\n   "b" }}')
        ('{{ "ab" }}', 1)

        >>> normalize_for_engine('{{ "already" }}')
        ('{{ "already" }}', 0)

        >>> normalize_for_engine('{{ "keep" "these\\\\n" }}')[1]
        0
    """
    source = template or ""
    joins = 0
    for _ in range(_MAX_PASSES):
        merged, count = _ADJACENT_LITERALS.subn(r'"\1\2"', source)
        if count == 0:
            break
        joins += count
        source = merged
    return source, joins


def normalized_for_engine(template: str) -> str:
    """Convenience wrapper returning only the template.

    Examples:
        >>> normalized_for_engine('{{ "a" "b" }}')
        '{{ "ab" }}'
    """
    return normalize_for_engine(template)[0]
