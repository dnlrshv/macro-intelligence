import io

from mi.core.ids import is_sha256, sha256_bytes, sha256_stream, sha256_text, uuid7


def test_uuid7_version_and_order() -> None:
    ids = [uuid7() for _ in range(200)]
    assert all(u.version == 7 for u in ids)
    assert len(set(ids)) == 200
    assert ids == sorted(ids)
    assert type(ids[0]).__name__ == "UUID" and type(ids[0]).__module__ == "uuid"


def test_sha256_helpers() -> None:
    empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_bytes(b"") == empty
    assert sha256_text("") == empty
    assert sha256_stream(io.BytesIO(b"abc" * 1000), chunk_size=7) == sha256_bytes(b"abc" * 1000)
    assert sha256_text("ü") == sha256_bytes("ü".encode())
    assert is_sha256(empty)
    assert not is_sha256(empty.upper())
    assert not is_sha256("abc")
