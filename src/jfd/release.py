"""公開前の検査、Dataset Card、アップロード。既定は dry-run。"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from pathlib import Path

from jfd import __version__

# docs/licensing.md で、出力の再配布と第三者による学習利用を確認できたモデルだけを載せる。
APPROVED = {"ATH-MaaS/Qwen-MT-Lumen", "google/gemma-4-31B-it", "WPS-Qingqiu/Qingqiu-MT-9B",
            "llm-jp/llm-jp-4.2-8b-thinking"}
SOURCE = "https://huggingface.co/datasets/josie-labs/JOSIE-Live-0-Duplex-422H"
CC = "https://creativecommons.org/licenses/by/4.0/"
_SECRETS = {
    "huggingface": re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    "anthropic": re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}"),
    "github": re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})"),
    "aws": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "assigned_key": re.compile(r"(?i)\b\w*(?:api_?key|secret|token|password)\s*[=:]\s*[\"']?[A-Za-z0-9+/_-]{32,}"),
}


class NotApproved(RuntimeError):
    """公開の条件を満たしていない。"""


def scan_secrets(paths: Iterable[Path]) -> list[dict]:
    """種類と場所だけを返し、値は出力しない。"""
    return [h for p in paths for h in scan_text(Path(p).read_bytes().decode("utf-8", errors="ignore"), str(p))]


def scan_text(text: str, where: str) -> list[dict]:
    hits = []
    for i, line in enumerate(text.splitlines(), 1):
        hit = next((n for n, r in _SECRETS.items() if r.search(line)), None)
        if hit:
            hits.append({"file": where, "line": i, "type": hit})
    return hits


def check_rights(model_ids: Iterable[str]) -> None:
    if bad := sorted(set(model_ids) - APPROVED):
        raise NotApproved(f"出力の公開条件を確認できていないモデル: {', '.join(bad)}（docs/licensing.md）")


def plan(folder: Path) -> list[dict]:
    folder = Path(folder)
    return [{"path": p.relative_to(folder).as_posix(), "size": p.stat().st_size,
             "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
            for p in sorted(folder.rglob("*")) if p.is_file()]


def upload(folder: Path, repo: str, confirm: str, api) -> str:
    if confirm != repo:
        raise NotApproved("dry-run で終了しました。公開するには --confirm に公開先と同じ名前を指定してください")
    if api.repo_exists(repo, repo_type="dataset"):
        old = [f for f in api.list_repo_files(repo, repo_type="dataset") if f != ".gitattributes"]
        if old:
            raise NotApproved(f"{repo} には既に {len(old)} 件のファイルがあります。上書きしません")
    else:
        # 先に非公開で作り、アップロード後の検証が済んでから公開設定に変える。
        api.create_repo(repo, repo_type="dataset", private=True)
    oid = api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder),
                            commit_message=f"Release {__version__}").oid
    # 申請なしで取れる時間を作らないよう、手動承認を確かめてから公開する。
    api.update_repo_settings(repo, repo_type="dataset", gated="manual")
    disable_community(api, repo)
    info, bad = _missing(api, repo, folder)
    if bad or info.gated != "manual":
        raise NotApproved(f"{repo} は非公開のままです。ファイルの不一致: {bad}、申請の設定: {info.gated}")
    api.update_repo_settings(repo, repo_type="dataset", private=False)
    return oid


def update(folder: Path, repo: str, confirm: str, api, old: str, old_tag: str, tag: str) -> str:
    """公開中の版を、想定した revision のときだけ 1 コミットで置き換える。前の版は履歴とタグに残る。"""
    if confirm != repo:
        raise NotApproved("dry-run で終了しました。更新するには --confirm に公開先と同じ名前を指定してください")
    if not (old_tag and tag):
        raise NotApproved("前の版と新しい版のタグを指定してください")
    live = api.dataset_info(repo)
    if live.sha != old or live.gated != "manual":
        raise NotApproved(f"{repo} は想定と違います（revision {live.sha}、申請の設定 {live.gated}）。更新しません")
    api.create_tag(repo, tag=old_tag, revision=old, repo_type="dataset", exist_ok=True)
    oid = api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder), parent_commit=old,
                            delete_patterns=["data/*"], commit_message=f"Release {tag}").oid
    info, bad = _missing(api, repo, folder)
    if bad or info.gated != "manual":
        raise NotApproved(f"更新後の確認に失敗しました。ファイルの不一致: {bad}、申請の設定: {info.gated}")
    api.create_tag(repo, tag=tag, revision=oid, repo_type="dataset")
    return oid


def resume(folder: Path, repo: str, confirm: str, api) -> str:
    """非公開の容量の上限で止まった送信の続き。手動承認を確かめて公開してから、足りないファイルだけを送る。"""
    if confirm != repo:
        raise NotApproved("dry-run で終了しました。公開するには --confirm に公開先と同じ名前を指定してください")
    files = plan(folder)
    info, missing, other = _compare(api, repo, folder, files)
    if other or not info.private:
        raise NotApproved(f"{repo} は途中で止まった非公開データではありません。違うファイル: {other}")
    api.update_repo_settings(repo, repo_type="dataset", gated="manual")
    disable_community(api, repo)
    if api.dataset_info(repo).gated != "manual":
        raise NotApproved(f"{repo} は非公開のままです。手動承認を確認できません")
    api.update_repo_settings(repo, repo_type="dataset", private=False)
    try:
        if missing:
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(folder), allow_patterns=missing,
                              commit_message=f"Release {__version__}")
        info, missing, other = _compare(api, repo, folder, files)
        if missing or other or info.gated != "manual":
            raise NotApproved(f"送信後の確認に失敗しました。不足: {missing}、違い: {other}、申請の設定: {info.gated}")
    except BaseException:
        api.update_repo_settings(repo, repo_type="dataset", private=True)
        raise
    return info.sha


def _compare(api, repo: str, folder: Path, files: list[dict]):
    """公開先に無いファイルと、手元と中身が違う（または手元に無い）ファイル。"""
    info = api.dataset_info(repo, files_metadata=True)
    remote = {s.rfilename: s for s in info.siblings if s.rfilename != ".gitattributes"}

    def same(f: dict, s) -> bool:
        if s.lfs:
            return s.lfs.sha256 == f["sha256"]
        data = (Path(folder) / f["path"]).read_bytes()
        return s.blob_id == hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()

    local = {f["path"]: f for f in files}
    return (info, [p for p in local if p not in remote],
            [p for p, s in remote.items() if p not in local or not same(local[p], s)])


def _missing(api, repo: str, folder: Path):
    info = api.dataset_info(repo, files_metadata=True)
    remote = {s.rfilename: s.size for s in info.siblings}
    return info, [f["path"] for f in plan(folder) if remote.get(f["path"]) != f["size"]]


def disable_community(api, repo: str) -> None:
    """Discussions と PR を無効にする。huggingface_hub の関数に無い設定なので、公式 API を直接呼ぶ。"""
    from huggingface_hub import utils

    r = utils.get_session().put(f"{api.endpoint}/api/datasets/{repo}/settings", headers=api._build_hf_headers(),
                                json={"discussionsDisabled": True})
    utils.hf_raise_for_status(r)


FRONT = """---
license: cc-by-4.0
language: [ja, en]
task_categories: [translation, text-generation]
tags: [full-duplex, spoken-dialogue, backchannels, barge-in, synthetic, machine-translated]
pretty_name: JOSIE-Live Japanese Text (unofficial)
configs:
- config_name: default
  data_files:
  - {split: train, path: data/train-*.parquet}
  - {split: validation, path: data/validation-*.parquet}
  - {split: test, path: data/test-*.parquet}
---

"""


def card(stats: dict, info: dict, lang: str) -> str:
    e, s = stats["events"], {"train": 0, "validation": 0, "test": 0, **stats["split"]}
    models = "\n".join(f"- [{m['id']}](https://huggingface.co/{m['id']}) revision `{m['revision']}` "
                       f"({m['license']}): {m['conversations']}" for m in info["models"])
    v = {**info, **e, **s, "models": models, "src": SOURCE, "cc": CC, "rev": stats["source_revision"]}
    return JA.format(**v) if lang == "ja" else FRONT + EN.format(**v)


REPO = "tts-dataset/JOSIE-Live-Japanese-Text"
USAGE = """```python
from datasets import load_dataset

ds = load_dataset("REPO", split="train")
for t in ds[0]["turns"]:
    print(t["speaker"], t["text_en"], "=>", t["text_ja"])
```""".replace("REPO", REPO)

EN = """# JOSIE-Live Japanese Text (unofficial)

[日本語](README_ja.md)

An unofficial English-Japanese parallel **text** derivative of
[JOSIE-Live-0-Duplex-422H]({src}) by **JOSIE Labs**. Not affiliated with or endorsed by
JOSIE Labs. No audio is included.

- Published conversations: {published} (train {train} / validation {validation} / test {test})
- Quarantined conversations: {quarantined}
- Source revision: `{rev}`; pipeline version: {code_version}
- Source events: {backchannel} backchannels, {barge_in} barge-ins, {tool_call} tool calls ({tool_error} errors),
  {quiet} quiet requests, {small_talk} small-talk waits

## Changes from the original
Turns, backchannels and coding task texts were machine-translated into Japanese. Events were re-linked to turn IDs,
Japanese insertion points were added, and whitespace was normalised. Tool result texts, programs and source lists were
left out; look them up in the original by `conversation_id`.

## Translation models (conversations)
{models}

## Versions
- `v1.1`: turns that an automatic review (not a human one) judged wrong, and later turns whose context changed, were
  translated again with the same model. Some errors remain. The flag `cut_completed` was added; the schema is unchanged.
- `v1.0`: first release. Load it with `revision="v1.0"`.

## Access
The dataset is public, but downloading requires an access request that is approved manually. Log in with
`hf auth login` after approval.

## Usage
""" + USAGE.replace("{", "{{").replace("}", "}}") + """

## Limitations
- Synthetic conversations: the original records `anthropic/claude-haiku-5-5` as its generator. Machine translation; no
  human reviewed every row. See `quality_flags`.
- `source_*_sec` are timings of the **English audio**. They are not Japanese timings.
- `anchor_end_char_ja` is a Unicode code point offset (0-based, exclusive). `anchor_confidence` is `medium` or `low`
  when the backchannel falls inside a sentence.
- Quality scores, when given, come from automatic evaluation, not human evaluation.
- Facts stated in the conversations are not verified.

## License
[CC BY 4.0]({cc}). Credit JOSIE Labs for the original and indicate that this is a modified, translated version.
"""

JA = """# JOSIE-Live 日本語テキスト版（非公式）

[English](README.md)

**JOSIE Labs** の [JOSIE-Live-0-Duplex-422H]({src}) を翻訳した、英日対訳の**テキスト**データセットです。
JOSIE Labs とは無関係の非公式な派生版で、音声は含みません。

- 公開会話数: {published}（train {train} / validation {validation} / test {test}）、隔離: {quarantined}
- 原典 revision: `{rev}`、作成プログラムの版: {code_version}
- 原典のイベント: 相づち {backchannel}、割り込み {barge_in}、ツール呼び出し {tool_call}（エラー {tool_error}）、
  静粛要求 {quiet}、待機中雑談 {small_talk}

## 原典からの変更
発話・相づち・コーディング課題文を日本語に機械翻訳し、イベントを発話 ID に対応付け直し、日本語での挿入位置を追加し、
空白を正規化しました。ツールの結果本文・プログラム・参照元一覧は含みません。`conversation_id` で原典を参照してください。

## 翻訳モデル（会話数）
{models}

## 版
- `v1.1`: 自動の品質確認（人手ではない）で誤りと判定した発話と、文脈が変わった後続の発話を、同じモデルで訳し直しました。
  一部の誤りは残っています。警告 `cut_completed` を追加しました。項目の構成は同じです。
- `v1.0`: 最初の公開版。`revision="v1.0"` で読めます。

## 利用申請
ページは公開していますが、ダウンロードには申請と手動の承認が必要です。承認後、`hf auth login` でログインして使います。

## 使い方
""" + USAGE.replace("{", "{{").replace("}", "}}") + """

## 制限と未検証事項
- 合成会話です。原典は生成モデルを `anthropic/claude-haiku-5-5` と記録しています。
- 訳は自動翻訳で、全件の人手確認はしていません。`quality_flags` を確認してください。
- `source_*_sec` は**英語音声**の時刻です。日本語の時刻ではありません。
- `anchor_end_char_ja` は Unicode コードポイント（先頭 0、終端を含まない）です。文の途中の相づちは
  `anchor_confidence` が `medium` または `low` になります。
- 品質評価を載せる場合は自動評価であり、人手評価ではありません。
- 会話中の事実関係は検証していません。

## ライセンス
[CC BY 4.0]({cc})。原典の著者 JOSIE Labs を表示し、翻訳・改変した版であることを示してください。
"""
