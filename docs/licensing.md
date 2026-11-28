# ライセンス・帰属表示およびモデル選定方針

本ドキュメントは、CrowdLoRA が利用するベースモデル・公開データセットの **Hugging Face カード実表記との突き合わせ結果**、配布物（マージ済み LoRA アダプター）のライセンス方針、および帰属表示の運用をまとめたものです（法的助言ではなく、公開メタデータ表記の確認記録です）。

---

## 1. ベースモデル・データセットのライセンス突き合わせ記録

確認日: 2026-11-28（Hugging Face Hub API `cardData.license` / `tags` との突き合わせ）

| 種別 | リポジトリ ID | 分野 / 用途 | `config.yaml` 表記 | HF カード実表記 | 備考 |
| --- | --- | --- | --- | --- | --- |
| ベースモデル | `huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2` | C++ / Python / 日本語 基盤 | `Apache-2.0` | `apache-2.0` | 原モデル `Qwen/Qwen3-1.7B` の Apache-2.0 を継承 |
| データセット | `open-r1/codeforces-cots` (`solutions_decontaminated`) | C++ (40%) | `CC-BY-4.0` | `cc-by-4.0` | 帰属表示が必要 |
| データセット | `nvidia/OpenCodeInstruct` | Python (25%) | `CC-BY-4.0` | `cc-by-4.0` | 帰属表示が必要 |
| データセット | `open-r1/codeforces-cots` (`solutions_py_decontaminated`) | Python (15%) | `CC-BY-4.0` | `cc-by-4.0` | 帰属表示が必要 |
| データセット | `wikimedia/wikipedia` (`20231101.ja`) | 日本語 (12%) | `CC-BY-SA-3.0` | `cc-by-sa-3.0`, `gfdl` | HF カード記載は CC-BY-SA-3.0 / GFDL（Wikipedia 現行本文は CC-BY-SA-4.0 へ移行） |
| データセット | `llm-jp/llm-jp-instructions` (`v1.0`) | 日本語 (8%) | `CC-BY-4.0` | `cc-by-4.0` | 帰属表示が必要 |
| 評価セット | `benchmarks/eval_set.jsonl` | 公開セルフチェック用 | `CC0-1.0` | `CC0-1.0` | 本リポジトリ独自のオリジナル作成問題 |

---

## 2. ベースモデルに abliterated 版を選定した理由と注意点（Issue #3）

* **選定理由**: 本プロジェクトの初期要件として「最新の Qwen 系小型検閲解除モデルをベースに、C++ / Python / 日本語の実用応答を分散ファインチューニングする」ことを目的としており、HF カードで `apache-2.0` が明記され、標準 `Qwen3ForCausalLM` 構造で Windows / Linux / Colab T4 無料枠の 4bit QLoRA と PEFT マージが安定動作する `huihui-ai/Huihui-Qwen3-1.7B-abliterated-v2` を採用しています。
* **注意点**:
  * abliterated 派生モデルは安全フィルタ（refusal）が緩和されているため、出力の妥当性・法令遵守は利用者の責任で検証してください。
  * 実験的派生モデルのため、公式 `Qwen/Qwen3-1.7B` に切り替えたい場合は Round 1 開始前に `config.yaml` の `base_model` 1か所を変更するだけで移行できます。

---

## 3. 配布物（マージ済みアダプター）のライセンスと CC-BY-SA の扱い

* **コード本体（CLI・スクリプト）**: `Apache-2.0`
* **マージ済み LoRA アダプター（`adapter_model.safetensors`）の配布方針**:
  * 学習データには `CC-BY-4.0`（帰属表示必須）および `wikimedia/wikipedia` 由来テキスト（`CC-BY-SA-3.0` / 現行 `CC-BY-SA-4.0` 継承条件付き）が含まれます。
  * 機械学習モデルの重みが学習データの「翻案物（二次的著作物）」に該当するかは法域・解釈により議論が分かれますが、CrowdLoRA では保守的かつ誠実な運用として以下を標準とします：
    1. リリースするすべてのマージ済みアダプター（GitHub Releases ZIP）に、**`metadata.json` の `sources` / `licenses` から自動生成した `ATTRIBUTION.md`** を同梱する。
    2. `CC-BY-SA` 系データを含むラウンドの配布物には、同データ由来のテキストを学習に含む旨と原典 URL・ライセンス表記を明記し、再配布者にも帰属表示の維持を推奨する（完全な Apache-2.0 単一条件での商用再配布が必要なフォーク運用では、`config.yaml` から `ja_wikipedia` を外すことで `CC-BY-4.0` のみで構成可能）。

---

## 4. 帰属表示（`ATTRIBUTION.md`）の自動生成

メンテナが `crowdlora release` を実行すると、マージ済みアダプターの `metadata.json` に含まれる全 `sources`・`licenses`・サンプル数から **`ATTRIBUTION.md`** が自動生成され、リリース ZIP と `rounds/round_NNN/` に同梱されます。単体で生成したい場合は以下を実行します：

```bash
uv run crowdlora attribution work/merged_adapter --output work/merged_adapter/ATTRIBUTION.md
```
