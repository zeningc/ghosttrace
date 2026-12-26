import numpy as np

from ghosttrace.content import (
    LEXICAL_FEATURES,
    ContentStore,
    HashingEncoder,
    clip,
    evidence_tokens,
    lexical_cues,
)


def test_cues():
    cues = dict(zip(LEXICAL_FEATURES, lexical_cues("HTTP 429, perhaps retry?"), strict=True))
    assert cues["has_error"] and cues["has_transient"] and cues["has_hedge"]
    assert cues["has_question"] and not cues["has_code_block"]
    assert lexical_cues("").shape == (len(LEXICAL_FEATURES),)


def test_evidence_tokens():
    tokens = evidence_tokens("In 1,974 Lindqvist read https://example.org/a and my_file in it")
    assert set(tokens) == {"1,974", "Lindqvist", "https://example.org/a", "my_file"}


def test_vectors_do_not_depend_on_the_order_of_access():
    encoder = HashingEncoder(32)
    store = ContentStore(encoder)
    first = store.vector("a first text")
    np.testing.assert_allclose(first, encoder.encode(["a first text"])[0])
    store.vector("another text")
    np.testing.assert_array_equal(first, store.vector("a first text"))
    assert not store.table.array[-1].any()


def test_long_payloads_keep_both_ends():
    text = clip("a" * 600 + "b" * 600)
    assert text.startswith("a" * 520) and text.endswith("b" * 260) and len(text) < 800
