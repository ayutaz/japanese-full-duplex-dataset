import hashlib

import pytest

from jfd import release


@pytest.mark.parametrize("text", [
    "hf_" + "a" * 34, "sk-ant-" + "x" * 40, "-----BEGIN OPENSSH " + "PRIVATE KEY-----",
    "CLOUDRIFT_API_KEY=" + "0f" * 32,
])
def test_secrets_are_found_without_printing_them(tmp_path, text):
    (tmp_path / "a.txt").write_text(f"x {text} y")
    hits = release.scan_secrets([tmp_path / "a.txt"])
    assert len(hits) == 1 and text not in str(hits)


def test_clean_text_and_placeholder_are_not_secrets(tmp_path):
    (tmp_path / "a.txt").write_text("CLOUDRIFT_API_KEY=\nhf_transfer を使う\n")
    assert release.scan_secrets([tmp_path / "a.txt"]) == []


def test_plan_lists_size_and_hash(tmp_path):
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "a.parquet").write_bytes(b"abc")
    (p,) = release.plan(tmp_path)
    assert p == {"path": "data/a.parquet", "size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}


STATS = {"conversations": 3, "hours": 1.0, "events": {"backchannel": 2, "barge_in": 1, "tool_call": 1,
         "tool_error": 0, "quiet": 1, "small_talk": 1}, "split": {"train": 1, "validation": 1, "test": 1},
         "source_revision": "rev"}
INFO = {"published": 3, "quarantined": 0, "code_version": "0.1.0", "models": [
    {"id": "ATH-MaaS/Qwen-MT-Lumen", "revision": "r", "license": "Apache-2.0", "conversations": 3}]}


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_card_keeps_attribution_and_limits(lang):
    c = release.card(STATS, INFO, lang)
    for need in ("JOSIE Labs", "https://huggingface.co/datasets/josie-labs/JOSIE-Live-0-Duplex-422H",
                 "https://creativecommons.org/licenses/by/4.0/", "ATH-MaaS/Qwen-MT-Lumen", "claude-haiku-5-5",
                 "load_dataset"):
        assert need in c
    assert ("license: cc-by-4.0" in c) == (lang == "en")


def test_upload_requires_exact_repo_confirmation(tmp_path):
    with pytest.raises(release.NotApproved):
        release.upload(tmp_path, "me/data", confirm="", api=None)


class FakeApi:
    def __init__(self, files=()):
        self.files, self.calls = list(files), []

    def repo_exists(self, repo, repo_type):
        return bool(self.files)

    def list_repo_files(self, repo, repo_type):
        return self.files

    def create_repo(self, *a, **k):
        self.calls.append("create")

    def upload_folder(self, *a, **k):
        self.calls.append("upload")
        return type("R", (), {"oid": "abc"})()


def test_upload_never_overwrites_existing_data(tmp_path):
    api = FakeApi(["data/train-00000.parquet"])
    with pytest.raises(release.NotApproved):
        release.upload(tmp_path, "me/data", confirm="me/data", api=api)
    assert api.calls == []


def test_unapproved_model_blocks_release():
    with pytest.raises(release.NotApproved):
        release.check_rights(["pfnet/plamo-3-translate-31b"])
    with pytest.raises(release.NotApproved):
        release.check_rights(["claude-opus-5-6"])
    release.check_rights(["ATH-MaaS/Qwen-MT-Lumen"])
