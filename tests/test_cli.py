"""縦断テスト: 自作会話 → 正規化・分割 → 模擬翻訳 → 検証 → Parquet 再読込。"""

import json

import pyarrow.parquet as pq
import pytest
from fixtures import conversation

from jfd import cli


@pytest.fixture
def raw(tmp_path):
    for f in range(3):
        d = tmp_path / "raw" / "recordings" / f"folder{f}"
        d.mkdir(parents=True)
        cs = {}
        for i in range(4):
            unique = " ".join(f"topic{'klm'[f]}{'abcd'[i]}{'efgh'[n % 4]}{chr(105 + n // 4)}" for n in range(60))
            cs[f"c{f}{i}"] = conversation(f"c{f}{i}", closing=f"Bye {unique}.")
        (d / "details.json").write_text(json.dumps(cs))
    return tmp_path


def run(*args):
    return cli.main([str(a) for a in args])


def test_vertical_slice(raw, capsys):
    work = raw / "work"
    assert run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1) == 0
    assert run("translate", "--work", work, "--model", "mock", "--run", raw / "run") == 0
    assert run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel") == 0
    assert run("verify", "--work", work, "--release", raw / "rel") == 0
    rows = [r for p in (raw / "rel" / "data").glob("*.parquet") for r in pq.read_table(p).to_pylist()]
    assert len(rows) == 12
    stats = json.loads((work / "stats.json").read_text())
    assert stats["conversations"] == 12 and stats["events"]["backchannel"] == 12


def test_translate_limits_to_split_and_records_progress(raw):
    work = raw / "work"
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    split = json.loads((work / "split.json").read_text())["assignments"]
    n = sum(v == "test" for v in split.values())
    assert run("translate", "--work", work, "--model", "mock", "--run", raw / "run", "--split", "test") == 0
    s = json.loads((raw / "run" / "summary.json").read_text())
    assert s["done"] == n > 0 and s["pending"] == 0


def test_verify_fails_with_nonzero_exit_when_release_is_incomplete(raw):
    work = raw / "work"
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    run("translate", "--work", work, "--model", "mock", "--run", raw / "run", "--limit", 3)
    run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel")
    assert run("verify", "--work", work, "--release", raw / "rel") == 1


def test_model_with_unsuitable_licence_is_refused_for_release(raw):
    with pytest.raises(SystemExit):
        run("translate", "--work", raw / "work", "--model", "plamo-3-translate-31b", "--run", raw / "run")


def test_release_dry_run_refuses_unapproved_translator_and_never_uploads(raw, capsys):
    work = raw / "work"
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    run("translate", "--work", work, "--model", "mock", "--run", raw / "run")
    run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel")
    with pytest.raises(cli.release.NotApproved, match="mock"):
        run("release", "--work", work, "--release", raw / "rel", "--repo", "me/data")


def test_release_dry_run_lists_files_and_writes_cards(raw, capsys, monkeypatch):
    work = raw / "work"
    monkeypatch.setattr(cli.release, "APPROVED", {"mock"})
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    run("translate", "--work", work, "--model", "mock", "--run", raw / "run")
    run("export", "--work", work, "--run", raw / "run", "--out", raw / "rel")
    capsys.readouterr()
    assert run("release", "--work", work, "--release", raw / "rel", "--repo", "me/data") == 0
    out = json.loads(capsys.readouterr().out)
    assert out["uploaded"] is False and out["secrets"] == []
    assert {"README.md", "README_ja.md"} <= {f["path"] for f in out["files"]}


def test_engine_override_sets_parallelism_and_precision():
    m = {"repo": "a/b", "revision": "r", "adapter": "lumen", "max_context": 4096,
         "engine": {"max_num_seqs": 512, "gpu_memory_utilization": 0.9}}
    cfg, engine = cli.engine_config(m, None, None, '{"max_num_seqs": 100, "quantization": "fp8"}')
    assert engine == {"max_num_seqs": 100, "gpu_memory_utilization": 0.9, "quantization": "fp8"}
    assert "fp8" in cfg.precision and 100 <= cfg.max_active <= 130
    assert cli.engine_config(m, None, None, None)[0].precision == "bf16"


@pytest.mark.parametrize(("override", "same"), [
    ({"max_num_seqs": 64, "gpu_memory_utilization": None, "max_num_batched_tokens": 32768}, True),
    ({"kv_cache_dtype": "fp8"}, False), ({"mamba_ssm_cache_dtype": "bfloat16"}, False),
    ({"speculative_config": {"method": "mtp"}}, False), ({"some_future_option": 1}, False),
])
def test_only_known_harmless_engine_options_keep_the_cache(override, same):
    m = {"repo": "a/b", "revision": "r", "adapter": "lumen", "max_context": 4096}
    base = cli.engine_config(m, None, None, None)[0].config_hash
    assert (cli.engine_config(m, None, None, json.dumps(override))[0].config_hash == base) is same


def test_judge_compares_every_run_with_the_first_in_one_load(raw, monkeypatch):
    from jfd import evaluate, pipeline
    from jfd.backends import Generation, MockBackend

    work = raw / "work" if (raw / "work").exists() else None
    runs = []
    for i in range(3):
        d = raw / f"run{i}"
        d.mkdir()
        conv = {"conversation_id": "c", "events": [],
                "turns": [{"turn_id": "t", "speaker": "user", "was_cut": False, "text_en": "Hi", "text_ja": f"訳{i}"}]}
        (d / "summary.json").write_text(json.dumps({"config": {"model_id": f"m{i}"}, "config_hash": f"{i}" * 64}))
        (d / "results.jsonl").write_text(json.dumps(conv, ensure_ascii=False) + "\n")
        runs.append(str(d))
    loads = []

    class Judge(MockBackend):
        def generate(self, prompts, params):
            def score(p, side):
                body = p.text.split(f"<{side}>\n")[-1].split(f"\n</{side}>")[0]
                return dict.fromkeys(evaluate.WEIGHTS, 90 if "訳0" in body else 50)
            return [Generation(json.dumps({s: score(p, s) for s in "AB"}), "stop", 1) for p in prompts]

    def backend(*a):
        loads.append(1)
        return Judge(), pipeline.RunConfig("judge", "r", "gemma", 32768)

    monkeypatch.setattr(cli, "_backend", backend)
    out = raw / "judged"
    assert cli.main(["judge", "--runs", *runs, "--judge", "x", "--out", str(out)]) == 0
    r = json.loads((out / "comparison.json").read_text())
    assert loads == [1] and work is None
    assert [c["baseline"].split("@")[0] for c in r["comparisons"]] == ["m0", "m0"]
    assert [c["candidate"].split("@")[0] for c in r["comparisons"]] == ["m1", "m2"]
    assert all(c["candidate_minus_baseline"]["total"]["mean"] == -40 for c in r["comparisons"])


def test_judge_only_model_cannot_translate(raw):
    with pytest.raises(SystemExit, match="評価専用"):
        cli.main(["translate", "--run", str(raw / "r"), "--model", "gpt-oss-120b", "--max-hours", "1"])


def test_model_settings_can_limit_simultaneous_conversations():
    # 会話を増やしすぎると、次の発話の前に prefix cache が追い出される
    m = {"repo": "a/b", "revision": "r", "adapter": "gemma", "max_context": 4096, "max_active": 16,
         "engine": {"max_num_seqs": 32}}
    assert cli.engine_config(m, None, None, None)[0].max_active == 16
    cfg, engine = cli.engine_config(m, None, None, '{"max_active": 20}')
    assert cfg.max_active == 20 and "max_active" not in engine and cfg.precision == "bf16"


def test_drafter_is_pinned_and_fetched_with_the_model(monkeypatch):
    from jfd import registry

    got = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo, revision, **k: got.append((repo, revision)))
    m = registry.load("gemma-4-31b-it")
    spec = m["engine"]["speculative_config"]
    registry.fetch_drafter(m)
    assert got == [(spec["model"], spec["revision"])] and len(spec["revision"]) == 40
    registry.fetch_drafter(registry.load("qwen-mt-lumen"))
    assert len(got) == 1


def test_fixes_carry_over_the_previous_run(raw):
    work = raw / "work"
    run("prepare", "--raw", raw / "raw", "--work", work, "--revision", "rev", "--workers", 1)
    run("translate", "--work", work, "--model", "mock", "--run", raw / "run")
    old = json.loads((raw / "run" / "summary.json").read_text())
    uid = json.loads((raw / "run" / "results.jsonl").read_text().splitlines()[0])["turns"][0]["turn_id"] + "#s0"
    (raw / "fixes.json").write_text(json.dumps({uid: "number"}))
    assert run("translate", "--work", work, "--model", "mock", "--run", raw / "run", "--fixes", raw / "fixes.json",
               "--carry-from", old["config_hash"]) == 0
    new = json.loads((raw / "run" / "summary.json").read_text())
    assert new["config_hash"] != old["config_hash"] and new["config"]["fixes_hash"]
    assert new["stats"]["fixed"] == 1 and new["stats"]["carried"] > new["stats"]["units"]
