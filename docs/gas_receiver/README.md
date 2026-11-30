# アカウント不要の匿名提出窓口（Google Apps Script + Google Drive）セットアップ手順

このフォルダの Google Apps Script (GAS) をメンテナの Google アカウントへ 1 回デプロイすると、**参加者は GitHub / Hugging Face / Cloudflare / Google のどのアカウントも一切持たずに、コマンド 1 個で自動提出まで完結**できるようになります。

## 仕組み（安全性と大容量対応の両立）

1. 参加者 CLI（`crowdlora run` / `crowdlora submit`）が、公開 GAS URL へ軽量 JSON（`submission_id`・`config_hash`・`size_bytes`・`bundle_sha256`）を送信します。
2. GAS 側が形式・サイズ上限（既定 100 MiB）・日次件数上限（既定 200 件/日）・任意で `ALLOWED_CONFIG_HASH` を検証します。
3. 問題なければ、GAS が Google Drive API v3 から **「その 1 ファイルの書き込みだけ許可する使い捨て Resumable Upload Session URI」** を発行して返します（OAuth トークンは一切露出しません。他ファイルの閲覧・削除も不可です）。
4. 参加者 CLI は `upload_url` が厳格に `https://www.googleapis.com/upload/drive/v3/files` であることを検証した上で、検証済み `.zip` を 8 MiB チャンクで直接 Google Drive へ送信します。
5. メンテナは Google Drive フォルダから回収し、`crowdlora unpack-submissions` → `crowdlora merge --compare` で全件セキュリティ検証＆非公開評価ゲートにかけます。

---

## メンテナ向けデプロイ手順（所要 2〜3 分）

1. [Google Apps Script](https://script.google.com/) を開き、**「新しいプロジェクト」**を作成します。
2. エディタの `Code.gs` をすべて消し、本フォルダの [`Code.gs`](Code.gs) の中身を貼り付けて保存します。
3. 左メニューの **「プロジェクトの設定（歯車アイコン）」** → **「「appsscript.json」マニフェスト ファイルをエディタで表示する」** を ON にし、エディタに戻って `appsscript.json` を [`appsscript.json`](appsscript.json) の内容に置き換えて保存します。
4. （任意）既存の保存先 Google Drive フォルダを指定したい場合：
   - プロジェクト設定 → **「スクリプト プロパティ」** に以下を設定します：
     - `DRIVE_FOLDER_ID`: 保存先フォルダの URL 末尾の ID（未設定の場合は初回実行時に `CrowdLoRA_Submissions` フォルダを自動作成します）
     - `ALLOWED_CONFIG_HASH`: 現行 `config.yaml` の `config_hash`（設定すると旧ラウンド提出を受付口で即ブロックできます。カンマ区切り複数指定可）
     - `MAX_DAILY_SUBMISSIONS`: 1 日あたりの受付上限（既定 `200`）
     - `MAX_FILE_BYTES`: 1 ファイルあたりのサイズ上限（既定 `104857600` = 100 MiB）
5. エディタ上部の関数一覧から **`setupFolder`** を選んで **「実行」** し、権限承認を完了します。
6. 右上の **「デプロイ」→「新しいデプロイ」→ 種類「ウェブアプリ」** を選びます：
   - **次のユーザーとして実行**: `自分`
   - **アクセスできるユーザー**: **`全員`**（※「Google アカウントを持つ全員」や「自分のみ」にすると匿名提出時に Google ログイン画面へリダイレクトされて失敗します）
   - デプロイ後に表示される **ウェブアプリ URL**（`https://script.google.com/macros/s/.../exec`）をコピーします。
7. 下の **`curl` 疎通チェック** でログイン不要の応答を確認したうえで、リポジトリの `config.yaml` の `repository.anonymous_submit_url` に貼り付けてコミット＆新しいリリースタグを切れば完了です！

> [!WARNING]
> **大学・組織の Google Workspace アカウント（`@*.ed.jp` / `@*.ac.jp` など）をご利用の場合**  
> 管理ポリシーにより、ウェブアプリの「アクセスできるユーザー: `全員`」が無効化されている、または設定しても外部アクセス時に `accounts.google.com/ServiceLogin` へリダイレクトされることがあります。  
> 下の `curl` チェックで `302` リダイレクトや HTML エラーが返る場合は、**個人の `@gmail.com` アカウントで GAS をデプロイ**し、そのデプロイ URL を `anonymous_submit_url` に設定してください（保存先の 5TB Google Drive フォルダを `@gmail.com` 側に共有して `DRIVE_FOLDER_ID` に指定するか、収集用フォルダから同期する構成が利用できます）。

```yaml
repository:
  github_repo: "stu2230085-maker/crowdlora"
  submissions_dir: "submissions"
  hf_repo: null
  anonymous_submit_url: "https://script.google.com/macros/s/AKfycb.../exec"
```

---

## 疎通確認・メンテナ回収コマンド

### 0. 匿名公開疎通チェック（`curl`）
Google ログインなしで JSON 応答が返るか先に確認します（GAS は正常時でも `script.googleusercontent.com/macros/echo?...` へ一度 `302` リダイレクトするため `-L` 付きで確認すると `HTTP/2 200` と `{"ok":true,...}` が返ります）。

```bash
curl -i -sSL "<WEB_APP_URL>"
```

- `Location: https://accounts.google.com/...` への `302` リダイレクトや `Page Not Found` などの HTML が返る場合は、「アクセスできるユーザー」が `全員` になっていないか、組織アカウントの制限により匿名公開がブロックされています（※ `curl -X POST -L` はリダイレクト先でも `POST` を維持してしまいエラーになるため、送信試験は下の `crowdlora submit` を使ってください）。

### 1. 動作確認（`config.yaml` を書き換える前に環境変数でテスト）
```bash
CROWDLORA_SUBMIT_URL="https://script.google.com/macros/s/.../exec" \
  uv run crowdlora submit --adapter work/adapter --via anonymous
```

### 2. Google Drive から回収して検証・マージする
Google Drive の `CrowdLoRA_Submissions` フォルダをローカル（例: `work/drive_inbox/`）へダウンロード／同期した後、以下を実行します：

```bash
# Zip Slip / pickle / safetensors / PII / config_hash を全件厳格検証しつつ安全展開
uv run crowdlora unpack-submissions --inbox work/drive_inbox --output work/drive_submissions

# 展開されたアダプター群を非公開ホールドアウト評価セットで実測再評価＆比較マージ
CROWDLORA_PRIVATE_EVAL_FILE=/path/to/private_eval.jsonl \
  uv run crowdlora merge --submissions work/drive_submissions --output work/merged_adapter --compare

# GPUなしデータ提出群からリプレイバッファを生成
uv run crowdlora build-replay --submissions work/drive_submissions --output work/replay.jsonl
```
