# CrowdLoRA

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/stu2230085-maker/crowdlora/blob/main/notebooks/crowdlora_colab.ipynb)

**費用ゼロ・サーバー不要・Hugging Face / Cloudflare アカウント不要**で回せる、非同期・分散 QLoRA ファインチューニング CLI です。
不特定多数の Windows / Linux PC や Google Colab 無料枠（T4 16GB）から **コマンド1個** で参加でき、C++・Python・日本語のライセンス明確な公開教材を分散収集・4bit QLoRA 学習し、検証済みの軽量 LoRA アダプター（`safetensors` のみ）を Pull Request として提出・重み付けマージします。

- **ベースモデル（`config.yaml` 1か所で指定）**: `huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2`（Apache-2.0 / HFアカウント不要 / T4 16GB で4bit QLoRA動作）

---

## 参加者向け：コマンド1個で参加する

Python・Git・`uv` が未導入でも、以下のコマンド1個で環境構築から収集・洗浄・学習・評価・PR提出まで自動で進みます（初回は必ず同意確認が表示されます）。

### 1. Google Colab 無料枠（T4 16GB）
上の **「Open in Colab」** ボタンをクリックし、ノートブック内の **コードセル1個を実行** するだけです（Google Drive マウント有効時は、Colab が途中切断されても再実行でチェックポイントから自動再開します）。

### 2. Windows（PowerShell に1行コピペして Enter）
```powershell
irm https://raw.githubusercontent.com/stu2230085-maker/crowdlora/main/scripts/run.ps1 | iex
```

### 3. Linux / WSL / macOS（ターミナルに1行コピペして Enter）
```bash
curl -LsSf https://raw.githubusercontent.com/stu2230085-maker/crowdlora/main/scripts/run.sh | sh
```

> **GPU がない PC の場合**: `nvidia-smi` で自動判定し、巨大な PyTorch をダウンロードせず軽量環境のまま **公開教材の収集・洗浄・データのみ PR 提出** を行います。

---

## 同意内容・データ収集および送信ポリシー（必ずお読みください）

CrowdLoRA は **初回実行時（および `config.yaml` の収集元・送信先変更時）に必ず同意確認（オプトイン）** を行います。同意しない場合、外部への提出・送信は一切行われずに終了します。

### 収集するデータ（許可された公開収集元・ライセンス明確・`robots.txt` 遵守）
各 PC ごとにランダムなシード／オフセットで少量ずつ取得し、全レコードに `source_url` と `license` を記録します。

| 収集元 ID | 分野 | 配分 | データセット | ライセンス |
| --- | --- | ---: | --- | --- |
| `cpp_codeforces_cots` | C++ | 40% | `open-r1/codeforces-cots` (`solutions_decontaminated`) | `ODC-BY-4.0` |
| `python_opencodeinstruct` | Python | 25% | `nvidia/OpenCodeInstruct` | `CC-BY-4.0` |
| `python_codeforces_cots` | Python | 15% | `open-r1/codeforces-cots` (`solutions_py_decontaminated`) | `ODC-BY-4.0` |
| `ja_wikipedia` | 日本語 | 12% | `wikimedia/wikipedia` (`20231101.ja`) | `CC-BY-SA-4.0` |
| `ja_instructions` | 日本語 | 8% | `llm-jp/llm-jp-instructions` (`v1.0`) | `CC-BY-4.0` |

取得したデータはローカルの `crowdlora clean` でスキーマ検証・許可ライセンス検証・重複排除・短文除去・**日英 PII フィルタ（メール・電話番号・住所）**・APIトークン漏洩レコードの破棄を行います。

### 絶対に収集・送信しないデータ
- あなたのローカルファイル、チャット履歴、ブラウザ履歴、個人メモ
- 環境変数、APIキー、認証トークン、SSH鍵、OSユーザー名・ローカルディレクトリ情報
- トークンやAPIキーはコードにもログにも一切出力・ハードコードしません

### 送信先と送信するファイル
- **送信先**: 公開 GitHub リポジトリ `https://github.com/stu2230085-maker/crowdlora` への Pull Request（初回提出時のみ GitHub 公式のブラウザワンクリック認証を使用します。認証をスキップした場合もローカルに検証済み `.zip` が保存されます）
- **GPU あり環境（アダプター提出: `submissions/adapters/<id>/`）**:
  1. `adapter_model.safetensors`（学習済み LoRA 重みのみ。`.bin` / `.pt` / `.pkl` 等の pickle 形式は提出前・CI・マージ時すべてで厳格拒否）
  2. `adapter_config.json`（LoRA rank / alpha / target_modules）
  3. `metadata.json`（`config_hash`、サンプル数、共通評価スコア、ライブラリバージョン、収集元とライセンス一覧、作成日時）
- **GPU なし環境（データのみ提出: `submissions/datasets/<id>/`）**:
  1. `dataset.jsonl`（公開収集元から取得し、PII・シークレット除去およびスキーマ検証済みの学習用 JSONL）
  2. `data_metadata.json`（`config_hash`、サンプル数、ライブラリバージョン、収集元とライセンス一覧、作成日時）

いつでも `uv run crowdlora consent --revoke` で同意を取り消せます。

---

## CLI コマンド一覧

```bash
# 参加者向け一括実行（GPU確認 → 同意 → collect → clean → train/eval → PR提出）
uv run crowdlora run
uv run crowdlora run --dry-run        # PR送信せず検証済みZIPまでローカル確認

# 個別ステップの実行
uv run crowdlora collect --samples 60 --output work/data/raw.jsonl
uv run crowdlora clean --input work/data/raw.jsonl --output work/data/clean.jsonl
uv run crowdlora train --data work/data/clean.jsonl --output work/adapter
uv run crowdlora eval                 # ベースモデルの共通ベンチマーク計測
uv run crowdlora eval --adapter work/adapter
uv run crowdlora submit --adapter work/adapter
uv run crowdlora submit --dataset work/data/clean.jsonl
uv run crowdlora consent --revoke     # 保存済み同意の撤回

# メンテナ向け：検証・品質ゲート・重み付けマージ比較
uv run crowdlora verify submissions/adapters/<id>
uv run crowdlora merge --submissions submissions --output work/merged_adapter --compare
```

---

## マージ済みアダプターの使い方（使う側での統合）

メンテナ側の RAM・ディスク容量を節約するため、配布物は **マージ済み LoRA アダプター単体（`safetensors`、約35MB）** までとしています。利用時は以下の数行でベースモデルに適用（必要なら `merge_and_unload()` で統合）できます。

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
- [x] **Phase 2 (評価＆品質ゲート)**: 共通評価セット `benchmarks/eval_set.jsonl`、`eval`、悪化アダプター除外の品質ゲート、`linear` / `ties` / `dare_ties` / `dare_linear` 横並び比較
- [x] **Phase 3 (配布＆1コマンド体験)**: 初回オプトイン同意フロー、GitHub PR 自動提出（`submit`）、一括実行（`run`）、`scripts/run.sh`・`scripts/run.ps1`、Colab 1セルノートブック、GitHub Actions 自動検証CI、README整備
- [x] **Phase 4 (ラウンド制設計)**: マージ済みアダプターを次ラウンドの出発点にする省メモリ・ゼロサーバー運用設計メモ（[`docs/round_design.md`](docs/round_design.md)）
