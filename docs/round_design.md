# CrowdLoRA ラウンド制（反復マージ運用）設計メモ

本ドキュメントは、**費用ゼロ・サーバー無し・Hugging Face / Cloudflare アカウント無し・メンテナ側省RAM/省ディスク**という制約を維持したまま、Round $t$ のマージ済みアダプター $M_t$ を次の Round $t+1$ の出発点として継続的にモデルを改善していく「ラウンド制」の設計方針をまとめたものです。

---

## 1. 全体ライフサイクル（GitHub 完結フロー）

ラウンドの切り替えは **GitHub Releases（無料・1ファイル最大2GB・匿名ダウンロード可）** と **`config.yaml` の更新** だけで完結させます。

```mermaid
flowchart TD
    R1["Round t 開始: config.yaml に round.id と親アダプターURL/SHA-256を設定"]
    P["参加者 PC / Colab: 1コマンドで crowdlora run 実行"]
    CI["GitHub Actions CI: safetensors限定・config_hash一致・PII検査を自動検証"]
    MG["メンテナ: crowdlora merge --compare で再評価＆品質ゲート"]
    GATE{"M_t の評価スコアが\n親 M_(t-1) を上回り\n各ドメイン劣化なし?"}
    REL["GitHub Releases へ M_t (safetensors 約35MB) と比較レポートを公開"]
    BUMP["config.yaml を Round t+1 用に更新 -> config_hash が自動更新"]
    NEXT["Round t+1 開始（旧ラウンド提出物は config_hash 不一致で自動除外）"]
    KEEP["Round t 延長（追加提出を待機 or ハイパラ見直し）"]

    R1 --> P --> CI --> MG --> GATE
    GATE -- "Yes (合格)" --> REL --> BUMP --> NEXT
    GATE -- "No (未改善)" --> KEEP
```

---

## 2. 親アダプター $M_t$ の継承方式の比較と推奨案

4bit NF4 QLoRA で Round $t+1$ の学習を行う場合、以下の2方式があります。

| 観点 | 方式A: Warm-Start LoRA（推奨・通常ラウンド） | 方式B: クライアント側ベース統合＋新規LoRA（節目ラウンド） |
| --- | --- | --- |
| 仕組み | 4bit ベースモデル $Q(W_0)$ に親アダプター $M_t$ の重みをロードし `is_trainable=True` で継続学習 | 参加者側 CPU RAM で $W_t = W_0 + s \cdot B_t A_t$ を統合後、4bit 再量子化して新規 LoRA を学習 |
| 参加者の追加DL | **約 35 MB**（GitHub Releases から `adapter_model.safetensors` のみ） | 約 35 MB（ただし統合時に FP16/BF16 ベース約 3.5 GB の一時展開が必要） |
| 必要メモリ (T4 16GB / Win 8GB) | **Round 1 と完全同一**（Colab T4・8GB GPU で余裕動作） | CPU RAM 8〜12 GB ＋ ディスク空き 5 GB 以上が必要 |
| 4bit 再量子化誤差の蓄積 | **ゼロ**（ベースモデル重みは不変） | ラウンドごとに NF4 再量子化誤差がわずかに蓄積 |
| 表現力の上限 | LoRA ランク $r=16$ の部分空間内 | 実効ランクが $r \times (\text{統合回数})$ に拡大 |

### 推奨するハイブリッド運用
1. **通常ラウンド（Round 1〜5 など）は方式A（Warm-Start LoRA）を採用**し、Colab 無料枠や一般 PC での動作安定性とゼロ誤差を優先します。
2. 共通評価セット（`benchmarks/eval_set.jsonl`）での改善幅が飽和してきた節目（例: 5ラウンドごと）のみ、希望者またはメンテナ環境で **方式B のクライアント側統合** を検討します（その場合もベースモデル本体は再配布せず、参加者側で `base_model + M_t` をローカル統合する方式を維持します）。

---

## 3. ラウンド制におけるマージの数理設計（差分 TIES / DARE マージ）

方式A（Warm-Start LoRA）で最も重要な落とし穴は、**マージ時の原点（ゼロ点）の扱い**です。

- Round 1 では全参加者の出発点が $M_0 = 0$ だったため、提出アダプター $\theta_i$ をそのまま `ties` / `dare_ties` に渡せました。
- しかし Round $t \ge 2$ では、全参加者が親アダプター $M_{t-1}$ から出発して学習するため、$\theta_i$ には親の知識 $M_{t-1}$ が大きく含まれています。そのまま `ties` / `dare_ties` で下位パラメータを剪定（prune）すると、**親アダプター $M_{t-1}$ が既に獲得した知識まで削ってしまう**リスクがあります。

### 解決策：親アダプターからの差分（Delta）に対してマージを行う

LoRA の `A` / `B` テンソルを直接引き算したり平均したりしても、意味のある差分にはなりません。同じ重み更新 $\Delta W$ を表す $(A, B)$ の組は無数にあり、`A` と `B` を別々に平均するのと同じ落とし穴にはまるためです。そこで本実装では、各アダプターを**積空間（実効的な重み更新 $\Delta W$）**に展開してから差分を取ります。

アダプター $i$ の実効的な重み更新を $W_i = s_i \, B_i A_i$（$s_i = \alpha_i / r_i$）、親アダプターのそれを $W_{t-1} = s_p \, B_p A_p$ として、各参加者 $i$ の有効な更新量を

$$\Delta_i = W_i - W_{t-1}$$

として抽出します。差分群 $\{\Delta_i\}$ と重み $\{w_i\}$（サンプル数と評価改善幅から算出）に対して `linear`（task arithmetic）/ `ties` / `dare_ties` / `dare_linear` を適用した上で、親に加算します：

$$W_t = W_{t-1} + \operatorname{Merge}\bigl(\{\Delta_i\},\, \{w_i\}\bigr)$$

最後に、$W_t$ を切り詰め SVD でランク $r$ の $(A, B)$ に再圧縮し（$B_t = U_r \sqrt{S_r}$, $A_t = \sqrt{S_r}\, V_r^{\top}$）、出力アダプター $M_t$ とします。これは低ランク近似のため、マージ結果の実効ランクが $r$ を超える場合は情報の一部が失われます。実装は `src/crowdlora/rounds.py` の `merge_adapters_with_parent_delta` を参照してください。

### LoRA スケーリング（`lora_alpha`）の整合

PEFT の `add_weighted_adapter` は出力アダプターの `lora_alpha` を `r`（スケーリング係数 $1.0$）に正規化します。Round 2 以降の SVD 再圧縮でも、出力アダプターの `lora_alpha` を `r`（スケーリング係数 $1.0$）に揃えて書き出します。Round $t+1$ で `config.yaml` の `lora_alpha`（例: `32`, スケーリング係数 $\alpha / r = 2.0$）と一貫性を保つため、親アダプターの `lora_B` をロード時に比率 $(r / \alpha)$ でスケーリング変換してから継続学習に入ることで、学習初期の出力分布を $M_{t-1}$ と数学的に完全一致させた状態でスタートできます。

---

## 4. `config.yaml` と `metadata.json` の拡張設計

既存スキーマとの後方互換を保ちつつ、`config.yaml` に以下の `round` セクションを追加します。

```yaml
round:
  id: 2
  # Round 1 の GitHub Releases アセットURL（HF/Cloudflareアカウント不要・匿名DL可）
  parent_adapter_url: "https://github.com/stu2230085-maker/crowdlora/releases/download/round-001/adapter_round_001.zip"
  # サプライチェーン改ざん防止のための必須 SHA-256 ダイジェスト
  parent_adapter_sha256: "sha256:..."
  # Round 1 完了時点の共通ベンチマーク評価スコア（Round 2 品質ゲートの基準値）
  parent_eval_score: 24.8500
  # Round 2 以降は親からの差分マージを既定にする
  merge_origin: "parent_delta"
```

### この設計で自動的に得られる安全性

1. **旧ラウンド提出物の自動ブロック**: `round` セクションも `AppConfig.compute_hash()` の計算対象に含めるため、ラウンドが1つ進むと `config_hash` が必ず変わります。古い設定のまま提出された Round $t-1$ のアダプターは、CI と `crowdlora merge` で自動拒否されます。
2. **親アダプターの改ざん防止**: 参加者クライアントは `parent_adapter_url` から ZIP を取得した直後に `parent_adapter_sha256` を照合し、さらに展開後のファイルに対して既存の `verify_submission_dir()`（`safetensors` 限定・偽装 pickle 拒否・`NaN`/`Inf` 検査）を通してからロードします。

---

## 5. 品質ゲート・破滅的忘却対策・データ重複回避

### 5.1 2段階の品質ゲート（非公開ホールドアウト・既定実測再評価・水増し耐性）
- **2層評価セット運用**:
  - 公開 `benchmarks/eval_set.jsonl` は参加者のローカル動作確認（セルフチェック）用とします。
  - メンテナ本番マージでは、リポジトリ外で保管する非公開ホールドアウト評価セットを環境変数 `CROWDLORA_PRIVATE_EVAL_FILE`（または `--eval-file`）で指定し、公開ベンチマークへの過学習・暗記提出を排除します。
- **提出単位のゲート（`crowdlora merge` の既定動作）**:
  - `quality_gate=True` の既定状態では **常にメンテナ側で実測再評価** を実行し、`metadata.json` の自己申告スコアをそのまま信用しません（検証・デバッグ目的で自己申告を信頼したい場合のみ `--trust-reported-scores` を明示指定）。
  - ベースモデル $W_0$ だけでなく **親アダプター $M_{t-1}$ のスコアを上回ること**（$\text{eval\_score}(\theta_i) > \text{eval\_score}(M_{t-1})$）を合格条件にします。
  - サンプル数による重み付けは上限付き対数スケール $\ln(1 + \min(N_i, N_{\text{cap}}))$（既定 $N_{\text{cap}} = 200$）を採用し、`sample_count` の水増しによるマージ支配を防止します。
- **ラウンド公開ゲート（メンテナリリース判定）**:
  - マージ結果 $M_t$ の全体スコアが $M_{t-1}$ を上回ること。
  - **ドメイン別劣化ガード（ペアード・ブートストラップ付き）**: `cpp`・`python`・`ja` の各ドメインで点推定が `max_domain_regression_pct`（既定 1.0%）超の悪化を示した場合、サンプルごとの損失差に対して決定論的ペアード・ブートストラップ（95% 片側下限 > 0）を確認し、小規模ベンチマークでの単発ノイズによる誤棄却を抑えつつ実質的なドメイン劣化をブロックします。

### 5.2 ラウンドごとのハイパラ調整と破滅的忘却の防止（GPUなしデータ提出の活用）
- 複数ラウンドで同じ高学習率（`2e-4`）を続けると直近バッチへ過学習しやすくなるため、ラウンド進行に合わせて `training.learning_rate` を緩やかに減衰させます（目安: Round 1 = `2.0e-4` → Round 2 = `1.5e-4` → Round 3 = `1.0e-4` → Round 4+ = `7.0e-5`）。
- GPU なし環境からの「データのみ提出（`submissions/datasets/*`）」は、以下のメンテナコマンドで検証・参加者横断の SHA-256 重複排除を行い、次ラウンドの破滅的忘却防止用リプレイバッファ（`work/replay.jsonl`）として活用します：
  ```bash
  uv run crowdlora fetch-submissions --category datasets --output work/pr_submissions
  uv run crowdlora build-replay --submissions work/pr_submissions --output work/replay.jsonl
  ```
- 収集データの C++ (40%) / Python (40%) / 日本語 (20%) 比率を維持しつつ、GPU を持たない参加者には **Google Colab 無料枠（T4 16GB）** での LoRA 学習参加も併せて案内します。

### 5.3 収集データの重複回避とリポジトリ肥大化防止
- **重複回避**: ラウンド終了時にメンテナが `rounds/round_001/manifest.json` へ採用済み提出物のメタ情報を記録し、データ提出群は `crowdlora build-replay` によるコンテンツ指紋（SHA-256）で参加者横断の重複を排除します。
- **Git リポジトリの容量管理**:
  - バイナリ本体はすべて参加者フォークまたはメンテナの GitHub Releases へ分離し、`submissions/` PR は 5KB 未満の軽量ポインタのみとします。さらに CI で `submissions/` 変更 PR の他ファイル改変を禁止しています。
  - 提出 PR はメンテナが `crowdlora fetch-submissions` で手元へ回収して検証・マージを実行し、最終マージ済みアダプター $M_t$（＋自動生成 `ATTRIBUTION.md`）を GitHub Releases に公開したうえで、提出 PR は「Merged in round-001」コメント付きでクローズする運用を推奨します。

---

## 6. 実装状況（全機能実装済み）

以下の機能はすべて本リポジトリに実装・テスト済みです：

1. `src/crowdlora/config.py`: `RoundSettings` および `EvaluationSettings`（`max_sample_count_cap`, `private_eval_env_var`）
2. `src/crowdlora/submit.py` & `src/crowdlora/remote.py`: 参加者フォーク GitHub Release ＋ 軽量ポインタ PR、およびアカウント不要の匿名 Google Drive Resumable Upload 提出（`docs/gas_receiver/`）、SSRF / SHA-256 / Zip Slip 検証付きダウンローダ
3. `src/crowdlora/train.py` & `src/crowdlora/rounds.py`: 親アダプターの SHA-256 検証・`lora_alpha` スケーリング整合・Warm-Start 引き継ぎ学習
4. `src/crowdlora/evaluate.py` & `src/crowdlora/merge.py`: 非公開ホールドアウト評価対応、既定実測再評価品質ゲート、上限付き対数重み、ペアード・ブートストラップ付きドメイン劣化ガード、`parent_delta` 積空間差分マージ
5. `crowdlora fetch-submissions` / `unpack-submissions` / `build-replay` / `attribution` / `release --bump-config`: Open PR ポインタ回収、匿名 Drive ZIP の安全展開検証、リプレイバッファ生成、`ATTRIBUTION.md` 同梱 GitHub Releases 公開、`rounds/round_NNN/manifest.json` 出力、`config.yaml` 自動更新
