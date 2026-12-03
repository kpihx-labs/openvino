"""Unit tests for the chat-template normalisation (minijinja compatibility)."""

from k_openvino.chat_template import normalize_for_engine, normalized_for_engine


class TestNormalizeForEngine:
    def test_joins_adjacent_literals_across_a_newline(self):
        template = '{{ raise_exception(\n    "must be a "\n    "JSON object."\n) }}'
        normalized, joins = normalize_for_engine(template)
        assert joins == 1
        assert '"must be a JSON object."' in normalized

    def test_joins_same_line_literals(self):
        normalized, joins = normalize_for_engine('{{ "a" "b" }}')
        assert (normalized, joins) == ('{{ "ab" }}', 1)

    def test_joins_chain_of_three_in_one_call(self):
        normalized, joins = normalize_for_engine('{{ "a" "b" "c" }}')
        assert normalized == '{{ "abc" }}'
        assert joins == 2

    def test_leaves_regular_template_unchanged(self):
        template = "{% if x %}Hi {{ name }}!{% endif %}"
        assert normalize_for_engine(template) == (template, 0)

    def test_leaves_backslash_contents_untouched(self):
        template = r'{{ "keep" "these\n" }}'
        assert normalize_for_engine(template)[1] == 0

    def test_convenience_wrapper_returns_only_the_template(self):
        assert normalized_for_engine('{{ "a" "b" }}') == '{{ "ab" }}'

    def test_empty_input_is_safe(self):
        assert normalize_for_engine("") == ("", 0)
