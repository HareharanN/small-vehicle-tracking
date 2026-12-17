from svt.weights import ensure_weights


def test_existing_weights_are_used_without_a_download(tmp_path):
    path = tmp_path / "model.pt"
    path.write_bytes(b"here")
    assert ensure_weights(path, "https://example.invalid/model.pt").read_bytes() == b"here"


def test_missing_weights_are_downloaded(tmp_path):
    source = tmp_path / "release.pt"
    source.write_bytes(b"weights")
    path = ensure_weights(tmp_path / "weights" / "model.pt", source.as_uri())
    assert path.read_bytes() == b"weights" and list(path.parent.iterdir()) == [path]
