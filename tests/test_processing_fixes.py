"""Regression tests for the processing fixes.

Pure-function tests only: no GPU, no Modal deploy, no network.
Run: python -m pytest tests -q
"""
from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from KaraokeGen.align import (  # noqa: E402
    _clamp_stretched_words, canonicalize_result, strip_confab_result,
)
from KaraokeGen.models import AlignmentResult, Segment, Word  # noqa: E402
from KaraokeGen.render import _parse_bg_color  # noqa: E402
from KaraokeGen.tagalog_g2p import tagalog_g2p  # noqa: E402
from KaraokeGen.word_ctc import _char_vocab  # noqa: E402


def test_three_digit_bg_color_is_expanded_for_ffmpeg():
    assert _parse_bg_color("#f00") == "0xff0000"
    assert _parse_bg_color("#ABC").lower() == "0xaabbcc"
    assert _parse_bg_color("#112233") == "0x112233"
    assert _parse_bg_color("not-a-color") == "0x101010"


def test_tagalog_gi_ge_are_plain_g_not_english_j():
    assert tagalog_g2p("giliw")[0] == "ɡ"
    assert tagalog_g2p("gising")[0] == "ɡ"
    assert tagalog_g2p("gitara")[0] == "ɡ"


def test_tagalog_ngg_digraph_is_reachable():
    assert tagalog_g2p("mangga") == ["m", "a", "ŋ", "ɡ", "a"]
    assert tagalog_g2p("manggi")[-2] == "ɡ"


def test_char_vocab_is_case_insensitive():
    class FakeTokenizer:
        def get_vocab(self):
            # wav2vec2-base-960h ships an UPPERCASE CTC vocabulary.
            return {"A": 1, "B": 2, "<pad>": 0, "[[email protected]": 3}

    assert _char_vocab(FakeTokenizer()) == {"a": 1, "b": 2}


def test_confab_words_are_dropped_after_apostrophe_normalization():
    words = [
        Word(text="don't", start=10.0, end=10.3),
        Word(text="forget", start=10.3, end=10.7),
        Word(text="to", start=10.7, end=10.8),
        Word(text="subscribe", start=10.8, end=11.4),
    ]
    result = AlignmentResult(
        segments=[Segment(words=words, start=10.0, end=11.4,
                          text="don't forget to subscribe")])
    strip_confab_result(result)
    seg = result.segments[0]
    assert seg.words == []
    # canonicalize runs after strip_confab in production — it must not
    # resurrect the removed words from its own bookkeeping.
    canonicalize_result(result)
    assert result.segments[0].text == ""


def test_canonicalize_keeps_text_of_wordless_segment():
    result = AlignmentResult(
        segments=[Segment(words=[], start=1.0, end=2.0, text="karaoke line")])
    canonicalize_result(result)
    assert result.segments[0].text == "karaoke line"


def test_clamped_word_never_gets_zero_duration():
    words = [
        Word(text="first", start=0.0, end=1.0),
        Word(text="late", start=20.0, end=20.3),
    ]
    result = AlignmentResult(
        segments=[Segment(words=words, start=0.0, end=20.3, text="first late")])
    _clamp_stretched_words(result, "/nonexistent.wav")
    late = result.segments[0].words[1]
    assert late.end > late.start
    assert late.end - late.start >= 0.03


def test_diagnostics_are_off_by_default_and_in_production():
    import inspect
    from KaraokeGen import align, ensemble, word_ctc

    param = inspect.signature(
        word_ctc.refine_word_timings).parameters["diagnostics"]
    assert param.default is False
    align_src = inspect.getsource(align)
    ens_src = inspect.getsource(ensemble)
    assert "diagnostics=False" in align_src
    assert "diagnostics=False" in ens_src


def test_modal_token_save_preserves_other_profiles():
    from local_app.server import _upsert_modal_token

    old = '[other]\ntoken_id = "ak-old"\ntoken_secret = "as-old"\n\n' \
          '[default]\ntoken_id = "ak-olddefault"\ntoken_secret = "as-olddefault"\n'
    new = _upsert_modal_token(old, "ak-new", "as-new")
    assert '[other]' in new and 'token_id = "ak-old"' in new
    assert 'token_secret = "as-old"' in new
    assert 'token_id = "ak-new"' in new
    assert 'token_secret = "as-new"' in new
