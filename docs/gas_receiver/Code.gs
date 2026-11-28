/**
 * CrowdLoRA Anonymous Submission Receiver (Google Apps Script)
 *
 * 参加者が GitHub / Hugging Face / Cloudflare / Google のどのアカウントも持たずに
 * 検証済み提出 ZIP をメンテナ管理の Google Drive フォルダへ直接送信するための
 * 使い捨て Resumable Upload セッション URL 発行エンドポイントです。
 *
 * セキュリティ設計:
 * - 参加者に渡すのは「単一ファイル書き込み専用・他ファイル閲覧不可・サイズ固定」の
 *   Google Drive Resumable Upload Session URI のみ（OAuth トークンは一切露出しません）。
 * - 受付入口で submission_id 形式、SHA-256 形式、サイズ上限、config_hash（任意）、
 *   日次受付件数上限をチェックします。
 * - 最終的な pickle 拒否・safetensors 検証・PII 検査・品質ゲートはメンテナ側
 *   (`crowdlora unpack-submissions` / `crowdlora merge`) で全件再検証します。
 */

const DEFAULT_MAX_FILE_BYTES = 104857600; // 100 MiB
const DEFAULT_MAX_DAILY_SUBMISSIONS = 200;

const SUBMISSION_ID_RE = /^(adp|ds)_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{8}$/;
const SHA256_RE = /^sha256:[0-9a-f]{64}$/;

/**
 * 初回セットアップ用（GAS エディタから 1 回実行すると権限承認と保存先フォルダ作成を行います）。
 */
function setupFolder() {
  const folderId = getOrCreateTargetFolderId_();
  Logger.log("CrowdLoRA submission target folder ID: " + folderId);
  return folderId;
}

/**
 * 疎通確認用エンドポイント（秘密情報やフォルダIDは返しません）。
 */
function doGet() {
  const props = PropertiesService.getScriptProperties();
  const maxBytes = parseInt(props.getProperty("MAX_FILE_BYTES") || String(DEFAULT_MAX_FILE_BYTES), 10);
  const maxDaily = parseInt(
    props.getProperty("MAX_DAILY_SUBMISSIONS") || String(DEFAULT_MAX_DAILY_SUBMISSIONS),
    10
  );
  return jsonResponse_({
    ok: true,
    service: "CrowdLoRA Anonymous Receiver",
    max_file_bytes: maxBytes,
    max_daily_submissions: maxDaily,
  });
}

/**
 * 匿名提出セッション発行エンドポイント。
 */
function doPost(e) {
  try {
    if (!e || !e.postData || !e.postData.contents) {
      return jsonResponse_({ ok: false, error: "Empty request body" });
    }

    let body;
    try {
      body = JSON.parse(e.postData.contents);
    } catch (_err) {
      return jsonResponse_({ ok: false, error: "Invalid JSON payload" });
    }

    if (!body || body.action !== "init_upload") {
      return jsonResponse_({ ok: false, error: "Unsupported action; expected 'init_upload'" });
    }

    const submissionId = String(body.submission_id || "");
    const kind = String(body.kind || "");
    const sizeBytes = Number(body.size_bytes);
    const bundleSha256 = String(body.bundle_sha256 || "");
    const configHash = String(body.config_hash || "");

    if (!SUBMISSION_ID_RE.test(submissionId)) {
      return jsonResponse_({ ok: false, error: "Invalid submission_id format" });
    }
    if (kind !== "adapter" && kind !== "dataset") {
      return jsonResponse_({ ok: false, error: "Invalid kind; expected 'adapter' or 'dataset'" });
    }
    if (!SHA256_RE.test(bundleSha256)) {
      return jsonResponse_({ ok: false, error: "Invalid bundle_sha256 format" });
    }
    if (!SHA256_RE.test(configHash)) {
      return jsonResponse_({ ok: false, error: "Invalid config_hash format" });
    }

    const props = PropertiesService.getScriptProperties();
    const maxBytes = parseInt(props.getProperty("MAX_FILE_BYTES") || String(DEFAULT_MAX_FILE_BYTES), 10);
    if (!Number.isInteger(sizeBytes) || sizeBytes <= 0 || sizeBytes > maxBytes) {
      return jsonResponse_({
        ok: false,
        error: "size_bytes out of allowed range (1.." + maxBytes + ")",
      });
    }

    const allowedHashesRaw = (props.getProperty("ALLOWED_CONFIG_HASH") || "").trim();
    if (allowedHashesRaw) {
      const allowedSet = allowedHashesRaw
        .split(",")
        .map(function (s) {
          return s.trim();
        })
        .filter(Boolean);
      if (allowedSet.indexOf(configHash) === -1) {
        return jsonResponse_({
          ok: false,
          error: "config_hash does not match the active round configuration",
        });
      }
    }

    // 日次受付上限チェック（LockService による排他制御）
    const quotaError = consumeDailyQuota_(props);
    if (quotaError) {
      return jsonResponse_({ ok: false, error: quotaError });
    }

    const folderId = getOrCreateTargetFolderId_();
    const filename = submissionId + ".zip";

    // Google Drive API v3 で単一ファイル専用の Resumable Upload Session URI を発行
    const driveMetadata = {
      name: filename,
      parents: [folderId],
      description:
        "CrowdLoRA anonymous submission (" +
        kind +
        ") | config_hash=" +
        configHash +
        " | sha256=" +
        bundleSha256,
      appProperties: {
        crowdlora_submission_id: submissionId,
        crowdlora_kind: kind,
        crowdlora_config_hash: configHash,
        crowdlora_sha256: bundleSha256,
      },
    };

    const initResp = UrlFetchApp.fetch(
      "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&supportsAllDrives=true",
      {
        method: "post",
        contentType: "application/json; charset=UTF-8",
        headers: {
          Authorization: "Bearer " + ScriptApp.getOAuthToken(),
          "X-Upload-Content-Type": "application/zip",
          "X-Upload-Content-Length": String(sizeBytes),
        },
        payload: JSON.stringify(driveMetadata),
        muteHttpExceptions: true,
      }
    );

    const status = initResp.getResponseCode();
    if (status < 200 || status >= 300) {
      return jsonResponse_({
        ok: false,
        error: "Drive resumable upload init failed with HTTP " + status,
      });
    }

    const headers = initResp.getAllHeaders();
    const uploadUrl = findHeaderCaseInsensitive_(headers, "location");
    if (!uploadUrl || uploadUrl.indexOf("https://www.googleapis.com/upload/drive/v3/files") !== 0) {
      return jsonResponse_({
        ok: false,
        error: "Drive API did not return a valid resumable upload Location header",
      });
    }

    return jsonResponse_({
      ok: true,
      submission_id: submissionId,
      upload_url: uploadUrl,
    });
  } catch (err) {
    return jsonResponse_({
      ok: false,
      error: "Internal receiver error: " + String(err && err.message ? err.message : err),
    });
  }
}

function getOrCreateTargetFolderId_() {
  const props = PropertiesService.getScriptProperties();
  const existing = (props.getProperty("DRIVE_FOLDER_ID") || "").trim();
  if (existing) {
    return existing;
  }
  const folder = DriveApp.createFolder("CrowdLoRA_Submissions");
  const newId = folder.getId();
  props.setProperty("DRIVE_FOLDER_ID", newId);
  return newId;
}

function consumeDailyQuota_(props) {
  const maxDaily = parseInt(
    props.getProperty("MAX_DAILY_SUBMISSIONS") || String(DEFAULT_MAX_DAILY_SUBMISSIONS),
    10
  );
  const lock = LockService.getScriptLock();
  lock.waitLock(15000);
  try {
    const todayKey = "DAILY_COUNT_" + Utilities.formatDate(new Date(), "UTC", "yyyyMMdd");
    const current = parseInt(props.getProperty(todayKey) || "0", 10);
    if (current >= maxDaily) {
      return "Daily anonymous submission quota reached (" + maxDaily + "/day); please retry tomorrow.";
    }
    props.setProperty(todayKey, String(current + 1));
    return null;
  } finally {
    lock.releaseLock();
  }
}

function findHeaderCaseInsensitive_(headers, targetLower) {
  for (const key in headers) {
    if (Object.prototype.hasOwnProperty.call(headers, key) && key.toLowerCase() === targetLower) {
      const val = headers[key];
      return Array.isArray(val) ? String(val[0] || "") : String(val || "");
    }
  }
  return "";
}

function jsonResponse_(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
