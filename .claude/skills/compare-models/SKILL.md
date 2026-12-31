---
name: compare-models
description: 翻訳モデルを比較・採点・選定するとき、新しい翻訳モデルを候補に加えるとき、プロンプトや文脈量を変えて品質を比べるときに使う。Claude や外部 API で翻訳したいという依頼のときにも読む。
---

# 翻訳モデルの比較

方法と配点は `docs/comparison.md`。

## 候補に加える条件
出力の再配布と**第三者による学習利用**の条件を規約本文で確認し、`docs/licensing.md` に記録する。
確認できたモデルだけを `src/jfd/data/models/` と `release.APPROVED` に加える。

- Claude（API でも Claude Code でも）は、Anthropic の事前承認をユーザーが示すまで訳文を作らない。
- PLaMo は保留。理由は `docs/licensing.md`。
- 外部の翻訳・LLM API に切り替えない。

## 進め方
1. 同じ `validation` 100 会話を、同じ文脈量で各モデルに訳させる。長い文脈は別条件として分ける。
2. `jfd judge --runs A B --judge <別系統のモデル> --out ...` で比べる。
3. `judge_is_candidate: true` の結果だけで決めない。別系統の評価器でも判定する。
4. 初回と再生成後の警告率、隔離数、速度、ピーク VRAM、費用を並べる。差が 95% 区間に収まるなら安定性と速度で選ぶ。
5. 設定を固定してから、`test` 100 会話で一度だけ確認する。`test` を見て設定を変えない。

自動評価を人手評価と呼ばない。測っていない数値を書かない。結果は `docs/comparison.md` に書く。
