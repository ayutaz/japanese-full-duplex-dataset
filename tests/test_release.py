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


def test_card_and_cli_share_the_publish_target():
    from jfd import cli

    assert release.REPO == "tts-dataset/JOSIE-Live-Japanese-Text"
    assert f'load_dataset("{release.REPO}"' in release.USAGE
    assert cli.parser().parse_args(["release", "--release", "r"]).repo == release.REPO


class HubApi(FakeApi):
    """公開設定の順番を記録する代役。"""

    def __init__(self, files=(), gate_works=True, lose=None):
        super().__init__(files)
        self.gate_works, self.lose, self.gated, self.private = gate_works, lose, False, None

    def create_repo(self, repo, repo_type, private):
        self.private = private
        self.calls.append(f"create private={private}")

    def upload_folder(self, *, folder_path, **k):
        self.calls.append("upload")
        self.remote = {f["path"]: f["size"] for f in release.plan(folder_path) if f["path"] != self.lose}
        return type("R", (), {"oid": "abc"})()

    def dataset_info(self, repo, files_metadata=False):
        sib = [type("S", (), {"rfilename": k, "size": v}) for k, v in self.remote.items()]
        return type("I", (), {"siblings": sib, "gated": self.gated, "private": self.private})

    def update_repo_settings(self, repo, *, repo_type, gated=None, private=None):
        if gated is not None:
            self.gated = gated if self.gate_works else False
            self.calls.append(f"gated={gated}")
        if private is not None:
            self.private = private
            self.calls.append(f"private={private}")


@pytest.fixture
def no_community(monkeypatch):
    monkeypatch.setattr(release, "disable_community", lambda api, repo: api.calls.append(f"community off {repo}"))


def test_release_is_gated_before_it_becomes_public(tmp_path, no_community):
    (tmp_path / "a.txt").write_text("x")
    api = HubApi()
    assert release.upload(tmp_path, "me/data", confirm="me/data", api=api) == "abc"
    assert api.calls == ["create private=True", "upload", "gated=manual", "community off me/data",
                         "private=False"]


@pytest.mark.parametrize("broken", [{"gate_works": False}, {"lose": "a.txt"}])
def test_release_stays_private_when_the_gate_or_upload_is_not_confirmed(tmp_path, broken, no_community):
    (tmp_path / "a.txt").write_text("x")
    api = HubApi(**broken)
    with pytest.raises(release.NotApproved, match="非公開のまま"):
        release.upload(tmp_path, "me/data", confirm="me/data", api=api)
    assert api.private is True


def test_community_is_turned_off_through_the_settings_api(monkeypatch):
    sent = []

    class Session:
        def put(self, url, headers, json):
            sent.append((url, json))
            return "response"

    monkeypatch.setattr("huggingface_hub.utils.get_session", lambda: Session())
    monkeypatch.setattr("huggingface_hub.utils.hf_raise_for_status", lambda r: sent.append(r))
    api = type("A", (), {"endpoint": "https://hub", "_build_hf_headers": lambda self: {}})()
    release.disable_community(api, "me/data")
    assert sent == [("https://hub/api/datasets/me/data/settings", {"discussionsDisabled": True}), "response"]


def test_card_says_access_needs_approval():
    assert "approval" in release.EN and "承認" in release.JA


class LiveApi(HubApi):
    """公開済みのデータセットの代役。"""

    def __init__(self, sha="old", gated="manual", private=False, **kw):
        super().__init__(["data/train-00000.parquet"], **kw)
        self.sha, self.gated, self.private, self.remote = sha, gated, private, {}

    def dataset_info(self, repo, files_metadata=False):
        i = super().dataset_info(repo)
        i.sha = self.sha
        return i

    def upload_folder(self, *, parent_commit=None, delete_patterns=None, **k):
        assert parent_commit == "old" and delete_patterns == ["data/*"]
        return super().upload_folder(**k)

    def create_tag(self, repo, *, tag, revision, repo_type, tag_message=None, exist_ok=False):
        self.calls.append(f"tag {tag}@{revision}")


def test_update_replaces_the_known_revision_and_keeps_the_old_one_tagged(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    api = LiveApi()
    assert release.update(tmp_path, "me/data", "me/data", api, old="old", old_tag="v1.0", tag="v1.1") == "abc"
    assert api.calls == ["tag v1.0@old", "upload", "tag v1.1@abc"]


@pytest.mark.parametrize("live", [{"sha": "other"}, {"gated": False}])
def test_update_stops_when_the_live_data_is_not_as_expected(tmp_path, live):
    api = LiveApi(**live)
    with pytest.raises(release.NotApproved):
        release.update(tmp_path, "me/data", "me/data", api, old="old", old_tag="v1.0", tag="v1.1")
    with pytest.raises(release.NotApproved):
        release.update(tmp_path, "me/data", "", LiveApi(), old="old", old_tag="v1.0", tag="v1.1")
    assert api.calls == []


def test_update_reports_files_that_did_not_arrive(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    api = LiveApi(lose="a.txt")
    with pytest.raises(release.NotApproved, match="a.txt"):
        release.update(tmp_path, "me/data", "me/data", api, old="old", old_tag="v1.0", tag="v1.1")


class PartialApi(HubApi):
    """容量の上限で、途中まで送って止まった非公開データセットの代役。"""

    def __init__(self, folder, sent, private=True, fail=False, **kw):
        super().__init__(["a.txt"], **kw)
        self.private, self.fail = private, fail
        self.remote = {f["path"]: f for f in release.plan(folder) if f["path"] in sent}

    def dataset_info(self, repo, files_metadata=False):
        sib = [type("S", (), {"rfilename": k, "size": v["size"], "blob_id": "",
                              "lfs": type("L", (), {"sha256": v["sha256"]})}) for k, v in self.remote.items()]
        return type("I", (), {"siblings": sib, "gated": self.gated, "private": self.private, "sha": "head"})

    def upload_folder(self, *, folder_path, allow_patterns, **k):
        self.calls.append(f"upload {allow_patterns}")
        if self.fail:
            raise OSError("storage limit")
        self.remote |= {f["path"]: f for f in release.plan(folder_path)
                        if f["path"] in allow_patterns and f["path"] != self.lose}


@pytest.fixture
def two_files(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.txt").write_text("y")
    return tmp_path


def test_resume_gates_then_publishes_then_sends_only_what_is_missing(two_files, no_community):
    api = PartialApi(two_files, {"a.txt"})
    assert release.resume(two_files, "me/data", "me/data", api) == "head"
    assert api.calls == ["gated=manual", "community off me/data", "private=False", "upload ['b.txt']"]


def test_resume_stays_private_when_the_gate_does_not_hold(two_files, no_community):
    api = PartialApi(two_files, {"a.txt"}, gate_works=False)
    with pytest.raises(release.NotApproved, match="非公開のまま"):
        release.resume(two_files, "me/data", "me/data", api)
    assert api.private is True and not any(c.startswith("upload") for c in api.calls)


def test_resume_refuses_unconfirmed_public_or_different_data(two_files, no_community):
    changed = PartialApi(two_files, {"a.txt"})
    changed.remote["a.txt"] = {**changed.remote["a.txt"], "sha256": "other"}
    unknown = PartialApi(two_files, {"a.txt"})
    unknown.remote["someone.txt"] = {"size": 1, "sha256": "z"}
    for api, confirm in ((PartialApi(two_files, {"a.txt"}), ""), (changed, "me/data"), (unknown, "me/data"),
                         (PartialApi(two_files, {"a.txt"}, private=False), "me/data")):
        with pytest.raises(release.NotApproved):
            release.resume(two_files, "me/data", confirm, api)
        assert api.calls == []


@pytest.mark.parametrize("broken", [{"fail": True}, {"lose": "b.txt"}])
def test_resume_goes_back_to_private_when_the_rest_does_not_arrive(two_files, broken, no_community):
    api = PartialApi(two_files, {"a.txt"}, **broken)
    with pytest.raises((OSError, release.NotApproved)):
        release.resume(two_files, "me/data", "me/data", api)
    assert api.private is True


@pytest.mark.parametrize("lang", ["ja", "en"])
def test_card_shows_models_as_a_readable_list(lang):
    stats = {"events": dict.fromkeys(("backchannel", "barge_in", "tool_call", "tool_error", "quiet", "small_talk"), 1),
             "split": {"train": 1}, "source_revision": "rev"}
    info = {"published": 1, "quarantined": 0, "code_version": "0",
            "models": [{"id": "google/gemma-4-31B-it", "revision": "r", "license": "Apache-2.0", "conversations": 7}]}
    c = release.card(stats, info, lang)
    assert "- [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) revision `r` (Apache-2.0): 7" in c
    assert "{'id'" not in c
