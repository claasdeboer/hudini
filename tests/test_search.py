"""Tests for hudini.search: the viewer's filter language in Python.

``tests/js/timeline_model.test.mjs`` holds the same cases for the
browser's copy; the two must agree.
"""

import pytest

from hudini.search import Run, Token, names_kind, parse_query, run_matches

TYPES = {"sureform 60": "stapler", "cadiere forceps": "grasper"}

MOUNT = Run("instrument", 1, "sureform 60", 110.0, instrument="sureform 60")
FIRE = Run("pedal", 1, "fire", 200.0, instrument="sureform 60", pedal="yellow")
CLAMP = Run("pedal", 1, "clamp", 160.0, instrument="sureform 60", pedal="blue")
POPUP = Run("popup", 1, "ready to fire", 120.0, instrument="sureform 60")
BANNER = Run("banner", None, "training instrument", 0.0)
RUNS = [MOUNT, FIRE, CLAMP, POPUP, BANNER]


def found(query: str) -> list[Run]:
    tokens = parse_query(query)
    return [run for run in RUNS if run_matches(run, tokens, TYPES)]


class TestParseQuery:
    def test_fields_phrases_and_aliases(self):
        assert parse_query('arm:3 pedal:COAG "tip in cannula" action:fire text:grip bogus:x') == [
            Token("arm", "3"),
            Token("pedal", "coag"),
            Token(None, "tip in cannula"),
            Token("pedal", "fire"),
            Token(None, "grip"),
            Token(None, "bogus x"),
        ]

    def test_a_minus_in_front_negates_a_token(self):
        assert parse_query('-pedal:fire -"tip in" tip-up -name:x') == [
            Token("pedal", "fire", negated=True),
            Token(None, "tip in", negated=True),
            Token(None, "tip up"),
            Token("name", "x", negated=True),
        ]
        assert parse_query("a - b") == [Token(None, "a"), Token(None, "b")]

    def test_a_name_token_is_a_field(self):
        assert parse_query("name:case_001") == [Token("name", "case 001")]

    @pytest.mark.parametrize("query", ["", "   ", '""'])
    def test_nothing_to_find_is_no_token(self, query):
        assert parse_query(query) == []


class TestRunMatches:
    def test_tokens_of_one_field_are_alternatives(self):
        assert found("pedal:fire") == [FIRE]
        assert found("pedal:fire pedal:clamp") == [FIRE, CLAMP]

    def test_fields_narrow_each_other(self):
        assert found("pedal:fire pedal:clamp arm:2") == []
        assert found("pedal:fire arm:1") == [FIRE]

    def test_plain_words_must_all_be_found(self):
        assert found("fire ready") == [POPUP]
        assert found("fire clamp") == []

    def test_an_instrument_token_finds_what_happened_while_it_was_mounted(self):
        assert found("instrument:sureform") == [MOUNT, FIRE, CLAMP, POPUP]
        assert found("instrument:stapler pedal:fire") == [FIRE]
        assert found("instrument:grasper") == []

    def test_a_kind_token_reads_the_kind_or_its_label(self):
        assert found("kind:pedal") == [FIRE, CLAMP]
        assert found("kind:press") == [FIRE, CLAMP]
        assert found("kind:banner") == [BANNER]

    def test_a_pedal_token_reads_the_action_or_the_pedal_color(self):
        assert found("pedal:yellow") == [FIRE]
        assert found("pedal:blue") == [CLAMP]

    def test_a_plain_word_reads_the_class_of_an_instrument(self):
        assert found("stapler") == [MOUNT]

    def test_a_negated_token_excludes_what_it_matches(self):
        assert found("instrument:sureform -pedal:fire") == [MOUNT, CLAMP, POPUP]
        assert found("-kind:pedal -kind:instrument") == [POPUP, BANNER]
        assert found("-fire") == [MOUNT, CLAMP, BANNER]
        assert found("pedal:fire -name:anything") == [FIRE]

    def test_a_control_token_names_the_instrument_under_control_or_its_class(self):
        held = Run("control", 1, "sureform 60", 150.0, instrument="sureform 60", end_s=180.0)
        tokens = parse_query("control:sureform")
        assert run_matches(held, tokens, TYPES)
        assert run_matches(held, parse_query("control:stapler"), TYPES)
        assert run_matches(held, parse_query("kind:control arm:1"), TYPES)
        assert not run_matches(held, parse_query("control:forceps"), TYPES)
        assert not run_matches(MOUNT, tokens, TYPES)

    def test_a_query_names_a_kind_by_its_field_or_a_kind_token(self):
        assert names_kind(parse_query("control:endoscope"), "control")
        assert names_kind(parse_query("kind:control arm:2"), "control")
        assert names_kind(parse_query('kind:"under control"'), "control")
        assert not names_kind(parse_query("instrument:endoscope"), "control")
        assert not names_kind(parse_query("-kind:control"), "control")

    def test_a_name_token_does_not_exclude_an_event(self):
        assert found("name:anything pedal:fire") == [FIRE]

    def test_a_run_goes_to_the_index_and_back(self):
        assert Run.from_wire(FIRE.to_wire()) == FIRE
