# CrowdLoRA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stu2230085-maker/crowdlora/blob/main/notebooks/crowdlora_colab.ipynb)

**費用ゼロ・サーバー不要・Hugging Face / Cloudflare アカウント不要**で回せる、非同期・分散 QLoRA ファインチューニング CLI です。
不特定多数の Windows / Linux PC や Google Colab 無料枠（T4 16GB）から **コマンド1個** で参加でき、C++・Python・日本語のオープンライセンス公開教材を分散収集・4bit QLoRA 学習し、検証済みの軽量 LoRA アダプター（`safetensors` のみ）を Pull Request として提出・重み付けマージします。

- **ベースモデル（`config.yaml` 1か所で指定）**: `huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2`（HF カード表記: `Apache-2.0` / HFアカウント不要 / T4 16GB で4bit QLoRA動作）
  - 選定理由と abliterated 派生モデル利用時の注意点（安全フィルタ緩和に関する留意点・公式 `Qwen/Qwen3-1.7B` への切替手順）は [`docs/licensing.md`](docs/licensing.md) を参照してください。

---

## 参加者向け：コマンド1個で参加する

Python・Git・`uv` が未導入でも、以下のコマンド1個で環境構築から同意確認・収集・洗浄・学習・評価・PR提出まで自動で進みます。
**初回は必ず大容量ダウンロード（CUDA PyTorch 約 3〜4 GB 等）の前に同意確認が表示されます**（同意しなければ即終了し、大容量ダウンロードも外部送信も一切行われません）。

> **セキュリティ上の注意**: ランチャースクリプトは改ざんリスクを抑えるため、既定で **固定リリースタグ（例: `v0.1.2`）** を取得し、任意の `gh` CLI ダウンロード時も公式 `checksums.txt` で SHA-256 照合を行います（開発版を試す場合のみ環境変数 `CROWDLORA_REF=main` を明示指定してください）。

### 1. Google Colab 無料枠（T4 16GB）
上の **「Open in Colab」** ボタンをクリックし、ノートブック内の **コードセル1個を実行** するだけです（既定では **Google Drive 権限不要**・Colab 内の一時領域で完結します。途中再開用チェックポイントを Drive に残したい場合のみ `USE_GOOGLE_DRIVE` にチェックを入れてください）。

### 2. Windows（PowerShell に1行コピペして Enter）
```powershell
irm https://raw.githubusercontent.com/stu2230085-maker/crowdlora/v0.1.2/scripts/run.ps1 | iex
```

### 3. Linux / WSL / macOS（ターミナルに1行コピペして Enter）
```bash
curl -LsSf https://raw.githubusercontent.com/stu2230085-maker/crowdlora/v0.1.2/scripts/run.sh | sh
```

> **GPU がない PC の場合（リプレイバッファ貢献モード）**: `nvidia-smi` で自動判定し、巨大な PyTorch をダウンロードせず軽量環境のまま **公開教材の収集・洗浄・データのみ PR 提出** を行います。提出された公開データはメンテナが `crowdlora build-replay` で参加者横断の重複排除を行い、ラウンド間の破滅的忘却を防ぐリプレイバッファとして活用します。LoRA 学習自体に貢献したい場合は、上の **Google Colab 無料枠（T4 16GB）** の利用をおすすめします。

---

## 同意内容・データ収集および送信ポリシー（必ずお読みください）

CrowdLoRA は **初回実行時（および `config.yaml` の収集元・送信先変更時）に、大容量ライブラリ・モデルのダウンロードや外部送信より前に必ず同意確認（オプトイン）** を行います。同意しない場合、大容量ダウンロードおよび外部への提出・送信は一切行われずに終了します。

### 収集するデータ（HF カード記載のオープンライセンス・`robots.txt` 遵守）
各 PC ごとにランダムなシード／オフセットで少量ずつ取得し、全レコードに `source_url` と `license` を記録します。HF カード実表記との突き合わせ記録・CC-BY-SA の扱い・配布物への帰属表示方針の詳細は **[`docs/licensing.md`](docs/licensing.md)** を参照してください。

| 収集元 ID | 分野 | 配分 | データセット | ライセンス（HF カード表記） |
| --- | --- | ---: | --- | --- |
| `cpp_codeforces_cots` | C++ | 40% | `open-r1/codeforces-cots` (`solutions_decontaminated`) | `CC-BY-4.0` |
| `python_opencodeinstruct` | Python | 25% | `nvidia/OpenCodeInstruct` | `CC-BY-4.0` |
| `python_codeforces_cots` | Python | 15% | `open-r1/codeforces-cots` (`solutions_py_decontaminated`) | `CC-BY-4.0` |
| `ja_wikipedia` | 日本語 | 12% | `wikimedia/wikipedia` (`20231101.ja`) | `CC-BY-SA-3.0`（現行本文は 4.0 移行） |
| `ja_instructions` | 日本語 | 8% | `llm-jp/llm-jp-instructions` (`v1.0`) | `CC-BY-4.0` |

> **匿名収集とレート制限について**: すべての収集元は Hugging Face `datasets-server` 公開 API をアカウント不要で利用します。多数端末から同時アクセスすると一時的なレート制限（HTTP 429）が発生する場合がありますが、指数バックオフ付きリトライで自動待機します（`--samples` を小さめにするか時間を空けて再実行してください）。

取得したデータはローカルの `crowdlora clean` でスキーマ検証・許可ライセンス検証・重複排除・短文除去・**日英 PII フィルタ（メール・電話番号・住所）**・APIトークン漏洩レコードの破棄を行います。

### 絶対に収集・送信しないデータ
- あなたのローカルファイル、チャット履歴、ブラウザ履歴、個人メモ
- 環境変数、APIキー、認証トークン、SSH鍵、OSユーザー名・ローカルディレクトリ情報
- トークンやAPIキーはコードにもログにも一切出力・ハードコードしません

### 送信先と送信するファイル（ゼロアカウント匿名提出 ＋ Git 容量ゼロ肥大化設計）
Git リポジトリの容量制限（推奨 1GB / 警告 5GB）を回避するため、**バイナリや大容量ファイルは Git コミットに一切含めません**。参加者の環境に合わせて以下の 2 経路を自動選択します（`--via auto` が既定）：

1. **アカウント不要の匿名提出（`config.yaml` の `repository.anonymous_submit_url` 設定時・GitHub 未認証なら自動選択）**:
   - **GitHub / Hugging Face / Cloudflare / Google のどのアカウントも一切不要**で、検証済み `.zip` をメンテナ管理の Google Drive 受付窓口（Google Apps Script で単一ファイル専用 Resumable Upload URL を発行）へ HTTPS で直接送信します。セットアップ手順は [`docs/gas_receiver/README.md`](docs/gas_receiver/README.md) を参照してください。
2. **GitHub 軽量ポインタ PR 提出（GitHub 認証済みまたは `--via github` 時）**:
   - 公開 GitHub リポジトリ `https://github.com/stu2230085-maker/crowdlora` への軽量ポインタ Pull Request（合計 5KB 未満）＋ 参加者フォーク上の GitHub Release アセットへ分離保存します。また CI では `submissions/` を変更する提出 PR が他ファイルを同時に変更することを禁止しています。
- **GPU あり環境（アダプター提出: `submissions/adapters/<id>/`）**:
  1. `adapter_model.safetensors`（学習済み LoRA 重みのみ → `.bin` / `.pt` / `.pkl` 等は提出前・展開時・CI・マージ時すべてで厳格拒否）
  2. `adapter_config.json`（LoRA rank / alpha / target_modules）
  3. `metadata.json`（`config_hash`、サンプル数、共通評価スコア、ライブラリバージョン、収集元とライセンス一覧、作成日時）
  4. `manifest.json`（GitHub PR 経由時のみ: Release URL・SHA-256・サイズ）
- **GPU なし環境（データのみ提出: `submissions/datasets/<id>/`）**:
  1. `dataset.jsonl`（PII・シークレット除去＆スキーマ検証済み）
  2. `data_metadata.json`（`config_hash`、サンプル数、ライブラリバージョン、収集元とライセンス一覧、作成日時）
  3. `manifest.json`（GitHub PR 経由時のみ: Release URL・SHA-256・サイズ）

いつでも `uv run crowdlora consent --revoke` で同意を取り消せます。

---

## CLI コマンド一覧

```bash
# 参加者向け一括実行（GPU確認 → 同意 → collect → clean → train/eval → 自動提出）
uv run crowdlora run
uv run crowdlora run --via anonymous  # GitHubアカウント無しで匿名Drive受付へ明示送信
uv run crowdlora run --dry-run        # 送信せず検証済みZIPまでローカル確認

# 個別ステップの実行
uv run crowdlora collect --samples 60 --output work/data/raw.jsonl
uv run crowdlora clean --input work/data/raw.jsonl --output work/data/clean.jsonl
uv run crowdlora train --data work/data/clean.jsonl --output work/adapter
uv run crowdlora eval                 # ベースモデルの公開ベンチマーク計測
uv run crowdlora eval --adapter work/adapter
uv run crowdlora submit --adapter work/adapter
uv run crowdlora submit --dataset work/data/clean.jsonl
uv run crowdlora consent --revoke     # 保存済み同意の撤回

# メンテナ向け：回収（GitHub PR または Google Drive ZIP）→ 非公開評価マージ → リプレイ生成 → Release 公開
uv run crowdlora fetch-submissions --output work/pr_submissions
uv run crowdlora fetch-submissions --category datasets --output work/pr_submissions
uv run crowdlora unpack-submissions --inbox work/drive_inbox --output work/drive_submissions
uv run crowdlora build-replay --submissions work/pr_submissions --output work/replay.jsonl
uv run crowdlora verify work/pr_submissions/adapters/<id>
CROWDLORA_PRIVATE_EVAL_FILE=/path/to/private_eval.jsonl \
  uv run crowdlora merge --submissions work/pr_submissions --output work/merged_adapter --compare
uv run crowdlora attribution work/merged_adapter --output work/merged_adapter/ATTRIBUTION.md
uv run crowdlora release --adapter work/merged_adapter --bump-config
```

> **品質ゲートの既定動作**: `crowdlora merge` は既定で **メンテナ側の実測再評価** を必須実行し（自己申告スコアの詐称を無効化）、サンプル数重みは上限付き対数重み `log1p(min(N, 200))` で水増し耐性を持ち、ドメイン別劣化ガードはペアード・ブートストラップ信頼区間で小規模ベンチマークのノイズを緩和します。公開 `benchmarks/eval_set.jsonl` は参加者のセルフチェック用であり、本番マージでは環境変数 `CROWDLORA_PRIVATE_EVAL_FILE`（または `--eval-file`）でメンテナ非公開ホールドアウト評価セットを指定することを推奨します。

---

## マージ済みアダプターの使い方（使う側での統合）

メンテナ側の RAM・ディスク容量と Git 容量を節約するため、配布物は **GitHub Releases 上のマージ済み LoRA アダプター単体（`safetensors` 約 35MB ＋ `ATTRIBUTION.md`）** までとしています。利用時は以下の数行でベースモデルに適用（必要なら `merge_and_unload()` で統合）できます。

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2"
tokenizer = AutoTokenizer.from_pretrained(base_id)
base_model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base_model, "path/to/merged_adapter")
# 完全に1モデルへ統合して保存したい場合:
# merged = model.merge_and_unload()
```

---

## 開発・テスト

```bash
# NVIDIA GPU (Linux / Windows)
uv sync --frozen --extra cuda
# CPU のみ（テスト・検証・省RAMマージ）
uv sync --frozen --extra cpu

uv run pytest -v
uv run ruff check src tests
```

## 実装フェーズ進捗

- [x] **Phase 1 (MVP)**: `config.yaml` / `uv.lock` 固定、`collect` → `clean` → `train`（中断再開）→ `verify` / `merge`、必須テスト
- [x] **Phase 2 (評価＆品質ゲート)**: 公開評価セット `benchmarks/eval_set.jsonl` + 非公開ホールドアウト対応（`CROWDLORA_PRIVATE_EVAL_FILE`）、既定実測再評価、水増し耐性 `log1p` 重み付け、ペアード・ブートストラップ劣化ガード、`linear` / `ties` / `dare_ties` / `dare_linear` 横並び比較
- [x] **Phase 3 (配布＆1コマンド体験)**: 大容量DL前の2段階オプトイン同意フロー、固定タグ＆SHA-256検証付きランチャー（`scripts/run.sh`・`scripts/run.ps1`）、軽量ポインタ PR＋GitHub Releases ゼロ肥大化提出（`submit`）、Colab 1セルノートブック、PR変更範囲制限付き GitHub Actions CI
- [x] **Phase 4 (ラウンド制本実装＆運用整備)**: Warm-Start 親継承学習、親からの積空間差分マージ（`parent_delta`）、リプレイバッファ統合（`build-replay`）、`ATTRIBUTION.md` 自動生成＆同梱、`fetch-submissions` / `release --bump-config`（[`docs/round_design.md`](docs/round_design.md)・[`docs/licensing.md`](docs/licensing.md)）

---

## 自動化ツール・寄稿ボット（Automated Contributors）

本リポジトリでは依存関係の保守とセキュリティ・品質レビューの継続的強化のため、以下の GitHub App を導入・設定しています：

- **[UniProject Renovate](https://github.com/apps/uniproject-renovate)** (`uniproject-renovate[bot]`) — [`renovate.json`](renovate.json) に基づき `pyproject.toml` / `uv.lock` および GitHub Actions の依存関係アップデート PR を自動管理
- **[CodeRabbit](https://github.com/apps/coderabbitai)** (`coderabbitai[bot]`) — [`.coderabbit.yaml`](.coderabbit.yaml) に基づき PR に対する日本語コードレビュー・セキュリティ検査（safetensors 限定・トークン漏洩・同意フロー・SSRF/Zip Slip 対策など）を自動実行
