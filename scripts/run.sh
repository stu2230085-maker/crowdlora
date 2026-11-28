#!/usr/bin/env sh
# CrowdLoRA 1-command launcher for Linux / WSL / macOS
# Usage:
#   curl -LsSf https://raw.githubusercontent.com/stu2230085-maker/crowdlora/main/scripts/run.sh | sh

set -eu

REPO_SLUG="${CROWDLORA_REPO:-stu2230085-maker/crowdlora}"
BRANCH="${CROWDLORA_BRANCH:-main}"
BASE_DIR="${CROWDLORA_HOME:-$HOME/.crowdlora}"
REPO_DIR="$BASE_DIR/repo"
WORK_DIR="$BASE_DIR/work"
BIN_DIR="$BASE_DIR/bin"

mkdir -p "$BASE_DIR" "$WORK_DIR" "$BIN_DIR"
export PATH="$BIN_DIR:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

echo "============================================================"
echo " CrowdLoRA One-Command Launcher (Linux / WSL / macOS)"
echo " Repository: https://github.com/$REPO_SLUG"
echo " Workspace : $BASE_DIR"
echo "============================================================"

# 1. Ensure uv is installed (no root privileges required)
if ! command -v uv >/dev/null 2>&1; then
    echo "[1/4] Installing uv package manager into $HOME/.local/bin ..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$BIN_DIR:$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# 2. Fetch or update repository (works even if git is not installed)
echo "[2/4] Preparing CrowdLoRA scripts ..."
if command -v git >/dev/null 2>&1; then
    if [ -d "$REPO_DIR/.git" ]; then
        git -C "$REPO_DIR" fetch --quiet origin "$BRANCH" || true
        git -C "$REPO_DIR" checkout --quiet "$BRANCH" 2>/dev/null || true
        git -C "$REPO_DIR" pull --quiet --ff-only origin "$BRANCH" || true
    else
        rm -rf "$REPO_DIR"
        git clone --depth 1 --branch "$BRANCH" "https://github.com/$REPO_SLUG.git" "$REPO_DIR"
    fi
else
    TMP_TGZ="$BASE_DIR/repo.tar.gz"
    curl -LsSf "https://github.com/$REPO_SLUG/archive/refs/heads/$BRANCH.tar.gz" -o "$TMP_TGZ"
    rm -rf "$REPO_DIR"
    mkdir -p "$REPO_DIR"
    tar -xzf "$TMP_TGZ" --strip-components=1 -C "$REPO_DIR"
    rm -f "$TMP_TGZ"
fi

# 3. Best-effort install of GitHub CLI (`gh`) for browser one-click PR auth (optional)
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
            echo "[Info] Installing standalone gh CLI v$GH_VER into $BIN_DIR for one-click PR submission ..."
            GH_TGZ="$BASE_DIR/gh.tar.gz"
            if curl -LsSf "https://github.com/cli/cli/releases/download/v${GH_VER}/gh_${GH_VER}_linux_${GH_ARCH}.tar.gz" -o "$GH_TGZ" 2>/dev/null; then
                tar -xzf "$GH_TGZ" -C "$BASE_DIR" "gh_${GH_VER}_linux_${GH_ARCH}/bin/gh" 2>/dev/null || true
                if [ -f "$BASE_DIR/gh_${GH_VER}_linux_${GH_ARCH}/bin/gh" ]; then
                    mv "$BASE_DIR/gh_${GH_VER}_linux_${GH_ARCH}/bin/gh" "$BIN_DIR/gh"
                    chmod +x "$BIN_DIR/gh"
                fi
                rm -rf "$GH_TGZ" "$BASE_DIR/gh_${GH_VER}_linux_${GH_ARCH}"
            fi
        fi
    fi
fi

# 4. Detect NVIDIA GPU & install exact lockfile environment
cd "$REPO_DIR"
SYNC_EXTRA=""
if command -v nvidia-smi >/dev/null 2>&1; then
    VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || true)"
    if [ -n "$VRAM_MB" ] && [ "$VRAM_MB" -ge 6000 ] 2>/dev/null; then
        echo "[3/4] NVIDIA GPU detected (${VRAM_MB} MB VRAM) -> syncing CUDA 4-bit QLoRA environment ..."
        SYNC_EXTRA="--extra cuda"
    else
        echo "[3/4] GPU VRAM below 6GB or unreadable -> syncing lightweight dataset-only environment ..."
    fi
else
    echo "[3/4] No NVIDIA GPU detected -> syncing lightweight dataset-only environment (no PyTorch download) ..."
fi

if [ -n "$SYNC_EXTRA" ]; then
    uv sync --frozen --python 3.12 --extra cuda
else
    uv sync --frozen --python 3.12
fi

# 5. Reconnect stdin to /dev/tty when launched via `curl | sh` so opt-in consent prompt works interactively
if [ ! -t 0 ] && [ -r /dev/tty ]; then
    exec </dev/tty
fi

echo "[4/4] Launching CrowdLoRA pipeline ..."
exec uv run crowdlora run --work-dir "$WORK_DIR" "$@"
