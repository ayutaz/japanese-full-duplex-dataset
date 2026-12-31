"""会話単位の重複グループ化と、カテゴリ配分つきの再現可能な分割。"""

from __future__ import annotations

import hashlib
import random
import re
from collections import Counter, defaultdict

QUOTA = {"normal": 20, "backchannel_heavy": 20, "barge_in": 20, "tool": 15, "quiet": 10,
         "small_talk": 5, "long": 10}
# 複数条件に該当する会話は、希少な条件を優先して 1 カテゴリに割り当てる。
PRIORITY = ["small_talk", "quiet", "tool", "long", "barge_in", "backchannel_heavy", "normal"]
LONG_SEC = 1000.0
BACKCHANNEL_HEAVY = 6


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big")


def _sketch(text: str, k: int = 128, n: int = 5) -> frozenset[int]:
    w = re.findall(r"\w+", text.lower())
    grams = {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
    return frozenset(sorted(map(_h, grams))[:k])


def duplicate_groups(texts: dict[str, str], threshold: float = 0.7, k: int = 128) -> dict[str, str]:
    """bottom-k スケッチによる近似 Jaccard が閾値以上の会話を同じグループにする。"""
    sk = {i: _sketch(t, k) for i, t in texts.items()}
    index = defaultdict(list)
    for i in sorted(sk):
        for v in sk[i]:
            index[v].append(i)
    shared: Counter = Counter()
    for ids in index.values():
        # 多数の会話が共有する定型句は類似の根拠にならない。
        if len(ids) <= 50:
            shared.update((a, b) for x, a in enumerate(ids) for b in ids[x + 1:])
    parent = {i: i for i in texts}

    def find(i: str) -> str:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (a, b), n in shared.items():
        if n < 5:
            continue
        union = sorted(sk[a] | sk[b])[:k]
        both = sk[a] & sk[b]
        if sum(v in both for v in union) / len(union) >= threshold:
            ra, rb = sorted((find(a), find(b)))
            parent[rb] = ra
    return {i: find(i) for i in texts}


def categories(m: dict) -> list[str]:
    hit = {
        "small_talk": m["n_small_talk"] > 0, "quiet": m["n_quiet"] > 0, "tool": m["n_tool_call"] > 0,
        "long": m["duration_sec"] >= LONG_SEC, "barge_in": m["n_barge_in"] > 0,
        "backchannel_heavy": m["n_backchannel"] >= BACKCHANNEL_HEAVY,
    }
    return [c for c in PRIORITY[:-1] if hit[c]] or ["normal"]


def make_split(metas: list[dict], groups: dict[str, str], seed: int) -> dict:
    """test（隔離評価）→ validation（開発比較）の順に抽出し、残りを train とする。

    評価用は重複グループを持たない会話だけから選ぶので、グループが分割をまたぐことはない。
    """
    metas = sorted(metas, key=lambda m: m["conversation_id"])
    size = Counter(groups.values())
    pools = defaultdict(list)
    for m in metas:
        if size[groups[m["conversation_id"]]] == 1:
            pools[categories(m)[0]].append(m["conversation_id"])
    rng = random.Random(seed)
    for c in PRIORITY:
        rng.shuffle(pools[c])
    assign = {m["conversation_id"]: "train" for m in metas}
    composition, shortage = {}, {}
    for name in ("test", "validation"):
        got: Counter = Counter()
        lack = {}
        for c in PRIORITY:
            take = pools[c][:QUOTA[c]]
            del pools[c][:QUOTA[c]]
            got[c] += len(take)
            assign.update(dict.fromkeys(take, name))
            if len(take) < QUOTA[c]:
                lack[c] = QUOTA[c] - len(take)
        for _ in range(sum(lack.values())):
            c = max(PRIORITY, key=lambda c: (len(pools[c]), c))
            if not pools[c]:
                break
            assign[pools[c].pop()] = name
            got[c] += 1
        composition[name] = {c: got[c] for c in QUOTA if got[c] or QUOTA[c]}
        shortage[name] = lack
    return {"seed": seed, "assignments": assign, "composition": composition, "shortage": shortage,
            "priority": PRIORITY, "quota": QUOTA, "long_sec": LONG_SEC, "backchannel_heavy": BACKCHANNEL_HEAVY}
