import hashlib
import stat

import pytest

from jfd import hub


def entry(path, data=b"", lfs=False):
    sha = hashlib.sha256(data).hexdigest()
    git = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    e = {"type": "file", "path": path, "size": len(data), "oid": git}
    if lfs:
        e["lfs"] = {"oid": sha, "size": len(data)}
    return e


def test_select_excludes_audio_and_unknown_files():
    tree = [
        entry("README.md"),
        entry("recordings/a/x.wav"),
        entry("recordings/a/x.json"),
        entry("recordings/a/details.json"),
        entry("recordings/a/metadata.jsonl"),
        entry("data/train.parquet"),
        {"type": "directory", "path": "recordings"},
    ]
    assert [e["path"] for e in hub.select_text_files(tree)] == [
        "README.md",
        "recordings/a/details.json",
        "recordings/a/metadata.jsonl",
        "recordings/a/x.json",
    ]


@pytest.mark.parametrize("lfs", [True, False])
def test_download_verifies_and_makes_file_read_only(tmp_path, lfs):
    e = entry("recordings/a/details.json", b"{}", lfs=lfs)
    hub.download_file(e, tmp_path, lambda path: b"{}")
    p = tmp_path / e["path"]
    assert p.read_bytes() == b"{}"
    assert not p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)


def test_download_rejects_corrupt_content_and_leaves_no_file(tmp_path):
    e = entry("details.json", b"good", lfs=True)
    with pytest.raises(hub.IntegrityError):
        hub.download_file(e, tmp_path, lambda path: b"evil")
    assert list(tmp_path.rglob("*")) == []


def test_download_skips_verified_existing_file(tmp_path):
    e = entry("details.json", b"good")
    hub.download_file(e, tmp_path, lambda path: b"good")

    def fail(path):
        raise AssertionError("再取得してはいけない")

    assert hub.download_file(e, tmp_path, fail) == "cached"


def test_download_rejects_path_escaping_root(tmp_path):
    with pytest.raises(ValueError):
        hub.download_file(entry("../evil.json"), tmp_path / "raw", lambda path: b"")


def test_timeout_while_reading_body_is_retried(monkeypatch):
    calls = []

    class Body:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            calls.append(1)
            if len(calls) < 3:
                raise TimeoutError
            return b"ok"

    monkeypatch.setattr(hub.urllib.request, "urlopen", lambda url, timeout: Body())
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    assert hub.fetch_bytes("https://example.invalid/x") == b"ok"
    assert len(calls) == 3


def test_file_list_is_fetched_again_when_the_connection_drops(monkeypatch):
    import http.client

    class Page:
        headers = {}

        def __init__(self, cut):
            self.cut = cut

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def read(self):
            if self.cut:
                raise http.client.IncompleteRead(b"[", 9)
            return b'[{"path": "README.md"}]'

    pages = [Page(True), Page(False)]
    monkeypatch.setattr(hub, "_get", lambda url: pages.pop(0))
    monkeypatch.setattr(hub.time, "sleep", lambda s: None)
    assert hub.list_tree("a/b", "rev") == [{"path": "README.md"}]
