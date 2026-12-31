from jfd import split


def meta(i, **kw):
    base = dict(conversation_id=f"c{i:04d}", duration_sec=100.0 + i % 7, n_backchannel=1, n_barge_in=0,
                n_tool_call=0, n_quiet=0, n_small_talk=0)
    return {**base, **kw}


def pool():
    out = [meta(i) for i in range(300)]
    out += [meta(1000 + i, n_backchannel=12) for i in range(80)]
    out += [meta(2000 + i, n_barge_in=2) for i in range(80)]
    out += [meta(3000 + i, n_tool_call=1) for i in range(80)]
    out += [meta(4000 + i, n_quiet=1) for i in range(60)]
    out += [meta(5000 + i, n_small_talk=1, n_tool_call=1) for i in range(30)]
    out += [meta(6000 + i, duration_sec=1500.0) for i in range(40)]
    return out


def test_near_duplicates_share_a_group_and_distinct_texts_do_not():
    a = " ".join(f"word{i}" for i in range(200))
    b = a.replace("word50 ", "changed ")
    c = " ".join(f"other{i}" for i in range(200))
    g = split.duplicate_groups({"a": a, "b": b, "c": c}, threshold=0.7)
    assert g["a"] == g["b"] != g["c"]


def test_split_meets_quota_and_is_reproducible():
    p = pool()
    groups = {m["conversation_id"]: m["conversation_id"] for m in p}
    r = split.make_split(p, groups, seed=7)
    assert r == split.make_split(list(reversed(p)), groups, seed=7)
    ids = {k: [x for x, v in r["assignments"].items() if v == k] for k in ("train", "validation", "test")}
    assert len(ids["test"]) == len(ids["validation"]) == 100
    assert sum(map(len, ids.values())) == len(p)
    assert r["composition"]["test"] == split.QUOTA


def test_duplicate_group_never_crosses_splits():
    p = pool()
    groups = {m["conversation_id"]: m["conversation_id"] for m in p}
    for i in range(0, 300, 2):
        groups[f"c{i + 1:04d}"] = f"c{i:04d}"
    a = split.make_split(p, groups, seed=1)["assignments"]
    seen = {}
    for cid, s in a.items():
        assert seen.setdefault(groups[cid], s) == s


def test_shortage_is_filled_from_other_categories_and_recorded():
    p = [m for m in pool() if not m["n_small_talk"]]
    r = split.make_split(p, {m["conversation_id"]: m["conversation_id"] for m in p}, seed=1)
    assert sum(r["composition"]["test"].values()) == 100
    assert r["shortage"]["test"] == {"small_talk": 5}
