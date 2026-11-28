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

### 送信先と送信するファイル（Git 容量ゼロ肥大化設計）
Git リポジトリの容量制限（推奨 1GB / 警告 5GB）を回避するため、**バイナリや大容量ファイルは Git コミットに一切含めず、公開リポジトリ無制限枠の GitHub Releases アセットに分離保存**します。

- **送信先**: 公開 GitHub リポジトリ `https://github.com/stu2230085-maker/crowdlora` への軽量ポインタ Pull Request（合計 5KB 未満）＋ 参加者フォーク上の GitHub Release アセット（初回提出時のみ GitHub 公式ブラウザワンクリック認証を使用。スキップ時も検証済み `.zip` をローカル保存）
- **GPU あり環境（アダプター提出: `submissions/adapters/<id>/`）**:
  1. `adapter_model.safetensors`（学習済み LoRA 重みのみ → 参加者フォークの GitHub Release アセットへ保存。`.bin` / `.pt` / `.pkl` 等は提出前・CI・マージ時すべてで厳格拒否）
  2. `manifest.json`（Release ダウンロード URL・SHA-256 ハッシュ・サイズ → PR へ記載）
  3. `adapter_config.json`（LoRA rank / alpha / target_modules → PR へ記載）
  4. `metadata.json`（`config_hash`、サンプル数、共通評価スコア、ライブラリバージョン、収集元とライセンス一覧、作成日時 → PR へ記載）
- **GPU なし環境（データのみ提出: `submissions/datasets/<id>/`）**:
  1. `dataset.jsonl`（PII・シークレット除去＆スキーマ検証済み → 参加者フォークの GitHub Release アセットへ保存）
  2. `manifest.json`（Release URL・SHA-256・サイズ → PR へ記載）
  3. `data_metadata.json`（`config_hash`、サンプル数、ライブラリバージョン、収集元とライセンス一覧、作成日時 → PR へ記載）

いつでも `uv run crowdlora consent --revoke` で同意を取り消せます。

---

## CLI コマンド一覧

```bash
# 参加者向け一括実行（GPU確認 → 同意 → collect → clean → train/eval → 軽量ポインタPR提出）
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

# メンテナ向け：mainを一切肥大化させずに回収 → 検証＆比較マージ → GitHub Release公開＆次ラウンド更新
uv run crowdlora fetch-submissions --output work/pr_submissions
uv run crowdlora verify work/pr_submissions/adapters/<id>
uv run crowdlora merge --submissions work/pr_submissions --output work/merged_adapter --compare
uv run crowdlora release --adapter work/merged_adapter --bump-config
```

---

## マージ済みアダプターの使い方（使う側での統合）

メンテナ側の RAM・ディスク容量と Git 容量を節約するため、配布物は **GitHub Releases 上のマージ済み LoRA アダプター単体（`safetensors`、約35MB）** までとしています。利用時は以下の数行でベースモデルに適用（必要なら `merge_and_unload()` で統合）できます。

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
- [x] **Phase 3 (配布＆1コマンド体験)**: 初回オプトイン同意フロー、軽量ポインタ PR＋GitHub Releases ゼロ肥大化提出（`submit`）、一括実行（`run`）、`scripts/run.sh`・`scripts/run.ps1`、Colab 1セルノートブック、GitHub Actions 自動検証CI、README整備
- [x] **Phase 4 (ラウンド制本実装＆設計メモ)**: Warm-Start 親継承学習、親からの積空間差分マージ（`parent_delta`）、ドメイン別劣化ガード、`fetch-submissions` / `release --bump-config`（[`docs/round_design.md`](docs/round_design.md)）
