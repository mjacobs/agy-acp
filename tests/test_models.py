from agy_acp.models import THINKING_LEVELS, expand_model_options, parse_model_id


def test_parse_plain_model():
    assert parse_model_id("gemini-3.5-flash") == ("gemini-3.5-flash", None)


def test_parse_thinking_suffix():
    assert parse_model_id("gemini-3.5-flash:high") == ("gemini-3.5-flash", "high")
    assert parse_model_id("gemini-3.1-pro-preview:extra_high") == (
        "gemini-3.1-pro-preview",
        "extra_high",
    )


def test_parse_unknown_suffix_is_part_of_name():
    # Unknown suffixes are NOT treated as thinking levels; the whole
    # string is the model name (future model names may contain colons).
    assert parse_model_id("gemini-x:custom") == ("gemini-x:custom", None)


def test_expand_model_options():
    opts = expand_model_options(["gemini-3.5-flash"])
    assert opts[0] == "gemini-3.5-flash"
    assert "gemini-3.5-flash:high" in opts
    assert len(opts) == 1 + len(THINKING_LEVELS)


def test_expand_dedupes_and_keeps_order():
    opts = expand_model_options(["a", "a", "b"])
    assert opts[0] == "a"
    assert opts.count("a:high") == 1
    assert opts.index("a") < opts.index("b")
