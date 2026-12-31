from types import SimpleNamespace as NS

from jfd.backends import VllmBackend, stop_strings


def result(stop_reason, finish="stop"):
    return VllmBackend._result(NS(outputs=[NS(text="訳", finish_reason=finish, stop_reason=stop_reason,
                                             token_ids=[1, 2])]))


def test_stopping_at_a_newline_is_told_apart_from_a_normal_end():
    assert result("\n").finish_reason == "newline"
    assert result(None).finish_reason == "stop"
    assert result(None, "length").finish_reason == "length"


def test_generation_stops_at_a_newline_only_for_single_line_sources():
    assert stop_strings("one line") == ["\n"]
    assert stop_strings("two\nlines") is None
