#!/usr/bin/env sh
# CrowdLoRA 1-command launcher for Linux / WSL / macOS
# Usage (pinned release tag recommended):
#   curl -LsSf https://raw.githubusercontent.com/stu2230085-maker/crowdlora/v0.1.0/scripts/run.sh | sh

set -eu

REPO_SLUG="${CROWDLORA_REPO:-stu2230085-maker/crowdlora}"
REF="${CROWDLORA_REF:-${CROWDLORA_BRANCH:-v0.1.0}}"
BASE_DIR="${CROWDLORA_HOME:-$HOME/.crowdlora}"
REPO_DIR="$BASE_DIR/repo"
WORK_DIR="$BASE_DIR/work"
BIN_DIR="$BASE_DIR/bin"

mkdir -p "$BASE_DIR" "$WORK_DIR" "$BIN_DIR"
export PATH="$BIN_DIR:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "============================================================"
echo " CrowdLoRA One-Command Launcher (Linux / WSL / macOS)"
echo " Repository: https://github.com/$REPO_SLUG (ref: $REF)"
echo " Workspace : $BASE_DIR"
echo "============================================================"

# 1. Ensure uv is installed (no root privileges required)
if ! command -v uv >/dev/null 2>&1; then
    echo "[1/5] Installing uv package manager into $HOME/.local/bin ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$BIN_DIR:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# 2. Fetch repository at pinned tag / commit SHA / branch (works even without git)
echo "[2/5] Preparing CrowdLoRA scripts (ref: $REF) ..."
if command -v git >/dev/null 2>&1; then
    if [ -d "$REPO_DIR/.git" ]; then
        git -C "$REPO_DIR" remote set-url origin "https://github.com/$REPO_SLUG.git" 2>/dev/null || true
    else
        rm -rf "$REPO_DIR"
        mkdir -p "$REPO_DIR"
        git -C "$REPO_DIR" init --quiet
        git -C "$REPO_DIR" remote add origin "https://github.com/$REPO_SLUG.git"
    fi
    git -C "$REPO_DIR" fetch --quiet --depth 1 origin "$REF"
    git -C "$REPO_DIR" -c advice.detachedHead=false checkout --quiet --force FETCH_HEAD
else
    TMP_TGZ="$BASE_DIR/repo.tar.gz"
    curl -LsSf "https://github.com/$REPO_SLUG/archive/$REF.tar.gz" -o "$TMP_TGZ"
    rm -rf "$REPO_DIR"
    mkdir -p "$REPO_DIR"
    tar -xzf "$TMP_TGZ" --strip-components=1 -C "$REPO_DIR"
    rm -f "$TMP_TGZ"
fi

# 3. Stage 1: Lightweight sync + GPU detection + mandatory opt-in consent BEFORE GB-scale downloads
cd "$REPO_DIR"
echo "[3/5] Syncing lightweight CLI environment for consent review ..."
uv sync --frozen --python 3.12

USE_CUDA=0
CONSENT_MODE="collect_only"
if command -v nvidia-smi >/dev/null 2>&1; then
    VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || true)"
    if [ -n "$VRAM_MB" ] && [ "$VRAM_MB" -ge 6000 ] 2>/dev/null; then
        USE_CUDA=1
        CONSENT_MODE="train"
        echo "[Info] NVIDIA GPU detected (${VRAM_MB} MB VRAM) -> 4-bit QLoRA train mode."
    else
        echo "[Info] GPU VRAM below 6GB or unreadable -> lightweight dataset-only mode."
    fi
else
    echo "[Info] No NVIDIA GPU detected -> lightweight dataset-only mode (no PyTorch download)."
fi

# Reconnect stdin to /dev/tty when launched via `curl | sh` so opt-in consent prompt works interactively
if [ ! -t 0 ] && [ -r /dev/tty ]; then
    exec </dev/tty
fi

CONSENT_YES=""
for arg in "$@"; do
    if [ "$arg" = "--yes" ] || [ "$arg" = "-y" ]; then
        CONSENT_YES="--yes"
        break
    fi
done

if [ -n "$CONSENT_YES" ]; then
    uv run crowdlora consent --accept --mode "$CONSENT_MODE" --yes
else
    uv run crowdlora consent --accept --mode "$CONSENT_MODE"
fi

# 4. Stage 2 (post-consent): SHA-256-verified optional gh CLI + CUDA sync (if GPU detected)
if ! command -v gh >/dev/null 2>&1 && [ -z "${GH_TOKEN:-}" ] && [ -z "${GITHUB_TOKEN:-}" ]; then
    OS_NAME="$(uname -s | tr '[:upper:]' '[:lower:]')"
    ARCH_NAME="$(uname -m)"
    GH_ARCH=""
    case "$ARCH_NAME" in
        x86_64|amd64) GH_ARCH="amd64" ;;
        aarch64|arm64) GH_ARCH="arm64" ;;
    esac
    if [ "$OS_NAME" = "linux" ] && [ -n "$GH_ARCH" ]; then
        GH_VER="$(curl -LsSf https://api.github.com/repos/cli/cli/releases/latest 2>/dev/null | sed -n 's/.*"tag_name":[[:space:]]*"v\([^"]*\)".*/\1/p' | head -n 1 || true)"
        if [ -n "$GH_VER" ]; then
            echo "[Info] Installing SHA-256-verified gh CLI v$GH_VER into $BIN_DIR for one-click PR submission ..."
            GH_ASSET="gh_${GH_VER}_linux_${GH_ARCH}.tar.gz"
            GH_BASE_URL="https://github.com/cli/cli/releases/download/v${GH_VER}"
            GH_TGZ="$BASE_DIR/$GH_ASSET"
            GH_SUMS="$BASE_DIR/gh_checksums.txt"
            if curl -LsSf "$GH_BASE_URL/$GH_ASSET" -o "$GH_TGZ" 2>/dev/null \
                && curl -LsSf "$GH_BASE_URL/gh_${GH_VER}_checksums.txt" -o "$GH_SUMS" 2>/dev/null; then
                EXPECTED_SHA="$(awk -v f="$GH_ASSET" '$2 == f { print $1; exit }' "$GH_SUMS")"
                ACTUAL_SHA=""
                if command -v sha256sum >/dev/null 2>&1; then
                    ACTUAL_SHA="$(sha256sum "$GH_TGZ" | awk '{print $1}')"
                elif command -v shasum >/dev/null 2>&1; then
                    ACTUAL_SHA="$(shasum -a 256 "$GH_TGZ" | awk '{print $1}')"
                fi
                if [ -n "$EXPECTED_SHA" ] && [ "$ACTUAL_SHA" = "$EXPECTED_SHA" ]; then
                    tar -xzf "$GH_TGZ" -C "$BASE_DIR" "gh_${GH_VER}_linux_${GH_ARCH}/bin/gh" 2>/dev/null || true
                    if [ -f "$BASE_DIR/gh_${GH_VER}_linux_${GH_ARCH}/bin/gh" ]; then
                        mv "$BASE_DIR/gh_${GH_VER}_linux_${GH_ARCH}/bin/gh" "$BIN_DIR/gh"
                        chmod +x "$BIN_DIR/gh"
                    fi
                else
                    echo "[Warn] gh CLI SHA-256 verification failed or sha256 tool missing; skipping optional gh install."
                fi
            fi
            rm -rf "$GH_TGZ" "$GH_SUMS" "$BASE_DIR/gh_${GH_VER}_linux_${GH_ARCH}"
        fi
    fi
fi

if [ "$USE_CUDA" -eq 1 ]; then
    echo "[4/5] Consent granted -> syncing CUDA 4-bit QLoRA environment (~3-4 GB) ..."
    uv sync --frozen --python 3.12 --extra cuda
else
    echo "[4/5] Consent granted -> using lightweight dataset-only environment."
fi

echo "[5/5] Launching CrowdLoRA pipeline ..."
exec uv run crowdlora run --work-dir "$WORK_DIR" "$@"
