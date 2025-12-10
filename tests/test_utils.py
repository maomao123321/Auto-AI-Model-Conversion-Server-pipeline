from app.utils import sanitize_model_id


def test_sanitize_model_id_stable():
    actual = sanitize_model_id("facebook/wav2vec2-base-960h")
    assert actual.startswith("facebook_wav2vec2-base-960h_")
    assert len(actual) == len("facebook_wav2vec2-base-960h_") + 8


def test_sanitize_model_id_unique():
    first = sanitize_model_id("model/a")
    second = sanitize_model_id("model/b")
    assert first != second

