# Mac から CloudRift を操作する

テキスト版の翻訳と、音声版の作成に使った手順です。音声版の環境とコマンドは [speech.md](speech.md) にあります。

## 1. 必要な VM

| 項目 | 必要量 | 理由 |
|---|---|---|
| GPU | RTX PRO 6000 96GB × 1 | Gemma 4 31B の BF16 が 62.6GB。48GB では Lumen と Qingqiu だけ実行可能。音声版も同じ機種で作成した |
| ディスク | 300GB 以上 | 重み（比較用を含む 3 モデルで約 111GB）、環境、データ。音声版の全会話は約 41GB |
| RAM | 64GB 以上 | 重みの読み込み |
| OS | Ubuntu 24.04 | |
| NVIDIA ドライバ | 580 以降（open kernel module） | lock した torch 2.14.0 が CUDA 13.0 系。PRO 6000 は open 版が必要 |
| ポート | SSH のみ | API は公開しない |

2026-12-31 に CloudRift API で確認した該当機種は `rtxpro6000-7-72-750-xam` の variant `1`
（7 vCPU / 72GiB / 794GiB、**$1.99/h**、`na_west_us_gr_1`、空き 2 台）。在庫と価格は契約時に再確認してください。

### 知っておくこと
- この拠点は永続ボリュームの対応表示がありません（`volume_types` が空）。**VM を終了するとデータは消える**前提で、
  途中状態をこまめに退避します。終了する前に、必要なファイルをすべて取得し、ハッシュを照合してください。
- 永続ボリュームを使える場合も、[残高が尽きると削除されます](https://docs.cloudrift.ai/features/volumes)。
- [ジョブを止めても VM の課金は続きます](https://docs.cloudrift.ai/features/billing)。一時停止中も同じです。
- VM の作成・停止・終了は、このプログラムからは行いません。

## 2. SSH 設定

`~/.ssh/config` の末尾に追記します（既存の設定は変更しない）。

```
Host cloudrift-jfd
  HostName <VM の IP>
  Port <SSH のポート。22 以外が割り当てられることもある>
  User <OS ユーザー（例: riftuser）>
  IdentityFile ~/.ssh/<秘密鍵のファイル名>
  IdentitiesOnly yes
  ForwardAgent no
  ServerAliveInterval 30
```

最初の 1 回だけ `ssh cloudrift-jfd` で接続し、ホスト鍵の指紋を CloudRift の画面と照合してください。
その後、`ssh -o BatchMode=yes cloudrift-jfd true` が無言で終われば準備完了です。

## 3. 保存先

永続ボリュームを `/mnt/jfd` にマウントした場合は既定値のままで動きます。
VM のディスクを使う場合は、消えることを承知したうえで次を設定します。

```bash
export JFD_ALLOW_EPHEMERAL=1
export JFD_REMOTE_ROOT=/home/riftuser/jfd/work
export JFD_REMOTE_DATA=/home/riftuser/jfd/data
export JFD_REMOTE_HF_HOME=/home/riftuser/jfd/hf
```

既存ディスクを初期化するコマンド（`mkfs`）は、このプログラムからは実行しません。

## 4. 実行

`scripts/remote` は Mac 側では uv 経由で起動します（`uv` が必要）。サーバー側は、uv を入れる前から使うため既定の `python3` で動きます。

```bash
scripts/remote check        # GPU・ディスク・マウント・書き込みの確認
scripts/remote sync         # 許可リストのコードだけを送る（.env・.git・データは送らない）
scripts/remote bootstrap    # uv.lock どおりに環境を作り、サーバー上でもテストする

scripts/remote run prep -- sh -c "jfd download && jfd prepare"
scripts/remote run smoke -- jfd translate --model gemma-4-31b-it --run {run} \
    --split validation --limit 3 --max-hours 0.5
scripts/remote status smoke
scripts/remote logs smoke
scripts/remote pull smoke                 # 集計だけ
scripts/remote pull smoke --checkpoint    # 途中状態も退避
scripts/remote stop smoke                 # このジョブだけを止める
```

ジョブは tmux で動くので、Mac がスリープしても続きます。同時に動かせるのは 1 つだけです。
`stop` は SIGTERM を送り、実行中のバッチを保存し終えるまで最大 10 分待ちます。

### 中断から再開する

```bash
scripts/remote run full-2 --resume full-1 -- jfd translate --model gemma-4-31b-it --run {run} --max-hours 4
```

VM を作り直した場合は、先に `scripts/remote sync`、`bootstrap`、`run prep`、`scripts/remote restore full-1` を実行します。

ジョブの状態: `done` 完了 / `paused` 上限に達して中断（再開可） / `stopped` 手動停止 / `failed` 失敗 / `lost` 監視と本体が消えた

### 一部だけを訳し直す

`fixes.json` は `{"<unit_id>": "<誤りの種類>"}` です。種類は `src/jfd/data/fixes.toml` にあり、`meaning:2` のように回数を付けると別の訳を試します。
入力文が同じ単位は、前の設定（`summary.json` の `config_hash`）の訳を引き継ぎます。

```bash
scripts/remote run fix1 --resume v11 -- jfd translate --model gemma-4-31b-it --run {run} \
    --fixes <サーバー上の fixes.json> --carry-from <前の config_hash> --max-hours 1.5
```

原典の取得が 429（回数制限）で止まる場合は、Mac の `data/work` を送ってハッシュを照合すれば、取得と前処理を省けます。

## 5. 認証情報

- `.env`（CloudRift の API キー）は Mac だけに置き、送信しません。
- Hugging Face への公開は、検証済みファイルを Mac に取得してから Mac の認証で行います。GPU 側に書き込みトークンを置きません。

## Gemma 4 31B を量子化なしで速く動かす設定（2026-12-31 に実測）

RTX PRO 6000 96GB × 1、vLLM 0.36.0、ドライバー 580 での値です。設定は `src/jfd/data/models/gemma-4-31b-it.toml` に入っています。

| 設定 | 毎秒の単位数 | prefix cache の再利用 |
|---|---:|---:|
| 100 会話を同時に進める | 約 2.4（文脈が増えた後） | 9% |
| 同時 16 会話 | 約 3.3 | 71% |
| 同時 16 会話 + 公式の補助モデル（MTP、3 トークン先読み） | 5.8（100 会話の通し） | 69% |

- KV キャッシュは約 3.5 万トークンしかなく、会話を増やすと次の発話の前にキャッシュが追い出される。
- 短い計測は、文脈が短い出だしだけを測るので速く出る。見積もりには 100 会話の通しを使う。
- 既定の FLASH_ATTN はドライバー 580 で起動しない。`attention_backend = "TRITON_ATTN"` と `VLLM_USE_FLASHINFER_SAMPLER=0` を使う。
