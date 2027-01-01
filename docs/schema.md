# データの形式

1 行 = 1 会話の入れ子 Parquet が正本です。JSONL も同じ項目です。定義は `src/jfd/export.py` の `SCHEMA` です。

## 会話

| 項目 | 内容 |
|---|---|
| `conversation_id` / `source_id` / `source_revision` | 原典の ID と固定した版 |
| `scenario` / `duration_sec` / `voice_user` / `voice_assistant` | 原典の値（長さは英語音声） |
| `turns` / `events` | 下記 |
| `translation` | `model_id`, `model_revision`, `adapter`, `prompt_hash`, `config_hash`, `checks_version` |
| `quality_flags` | 会話内の警告の種類 |

## `turns`（原典の順）

| 項目 | 内容 |
|---|---|
| `turn_id`, `index`, `speaker` | `speaker` は `user` / `assistant`。必ず交互 |
| `text_en`, `text_ja` | **実際に発話された部分**と、その訳 |
| `planned_text_en` | 予定していた全文。割り込みで話されなかった部分は訳さず、英語だけを残す |
| `was_cut`, `cut_mid_word` | 途中で切れたか |
| `source_start_sec`, `source_end_sec`, `words` | **英語音声**の時刻 |
| `quality_flags`, `provenance` | 残った警告、試行回数、初回の警告 |

## `events`

| `type` | `kind` | `anchor_turn_id` | `related_turn_ids` |
|---|---|---|---|
| `backchannel` | understood / continue / glad / sympathy / agree / surprise | 相づちを挟むユーザー発話 | – |
| `barge_in` | – | 切られた助手の発話 | 割り込んだ発話 |
| `tool_call` | web / coding / python_calculation | 「調べます」と言った発話 | 回答までの助手の発話 |
| `small_talk` | – | 同上 | 待機中の発話 |
| `quiet` | name / activity / timer | 静粛を頼んだ発話 | 解除した発話（timer は無し） |

相づちの位置:

- `anchor_end_char_ja` — `text_ja` の先頭からの Unicode コードポイント数（0 始まり、終端を含まない）
- `anchor_prefix_ja` — そこまでに聞こえた日本語。`text_ja[:anchor_end_char_ja]` と一致する
- `heard_text_en`, `anchor_end_char_en` — 英語側の同じ情報
- `anchor_confidence` — `high` 文の切れ目 / `medium` 節の切れ目（読点など） / `low` 句の途中（`anchor_needs_review` が付く）

相づちは `events` だけにあり、`turns` には含まれません。`barge_in` の `source_start_sec` は割り込みの開始、
`source_end_sec` は助手が止まった時刻です。`tool_task_en` / `tool_task_ja` はコーディング課題文です。

## 警告（`quality_flags`）

`number` 原文の数が訳に見当たらない / `negation` 否定が見当たらない / `length` 長さが不自然 /
`anchor_needs_review` 相づち位置が句の途中、`foreign` 原文にない他言語の文字の混入 /
`cut_completed` 割り込みで切れた発話の訳が文として閉じている（v1.1 から）。いずれも機械的な検査で、誤検知を含みます。

空訳・途中切れ・日本語以外・反復・指示文の混入が再生成でも直らない会話は公開せず、`quarantine.json` に ID と理由を載せます。

## 原典との違い

- 空白の連続を 1 つに正規化しています。
- 待機中雑談のある会話では、原典のイベントの `user_turn` / `assistant_turn` が発話の並びとずれるため
  （相づち 262 件、割り込み 117 件）、時刻と本文で対応付け直しました。
- ツールの結果本文（`reference_text`）、プログラム、検索語、参照元は含みません。
