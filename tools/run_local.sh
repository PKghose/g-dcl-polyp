#!/usr/bin/env bash
# Run the pipeline under WSL2/Linux and mirror every log into the connected
# folder, so Claude can read progress and diagnose failures without copy-paste.
#
#   bash tools/run_local.sh
#
# Edit CONFIG / SHARED / STAGES below. Logs land in $SHARED/runs_logs/.
set -uo pipefail

# ---- edit these ---------------------------------------------------------- #
CONFIG="configs/polyp_4gb.yaml"
# under WSL your Windows desktop is visible at /mnt/c/...
SHARED="${SHARED:-/mnt/c/Users/partho.ghose/Desktop/Cloude}"
STAGES="${STAGES:-probe gan synth ssl seg}"
ARMS="no-pretrain simclr+DA gdcl gdcl-style-split-0"
# -------------------------------------------------------------------------- #

LOGDIR="$SHARED/runs_logs"
mkdir -p "$LOGDIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

has_stage() { [[ " $STAGES " == *" $1 "* ]]; }

run_stage() {
  local name="$1"; shift
  local log="$LOGDIR/$name.log"
  echo; echo "=== $name ==="; echo "log -> $log"
  { echo "### $name started $(date -Is)"; echo "### command: $*"; } > "$log"
  # 2>&1 so tracebacks and OOM messages reach the log, not just the terminal
  "$@" 2>&1 | tee -a "$log"
  local code=${PIPESTATUS[0]}
  echo "### $name exited $code at $(date -Is)" >> "$log"
  [[ $code -ne 0 ]] && echo "$name FAILED (exit $code) -- see $log" >&2
  return 0
}

{
  echo "### env $(date -Is)"
  nvidia-smi 2>&1 || echo "nvidia-smi not found"
  python -c "import torch;print('torch',torch.__version__);print('cuda',torch.cuda.is_available());print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')" 2>&1
} | tee "$LOGDIR/00_env.log"

FITTED="${CONFIG%.yaml}_fitted.yaml"
if has_stage probe; then
  run_stage 01_probe python tools/fit_gpu.py --config "$CONFIG" --out "$FITTED"
  [[ -f "$FITTED" ]] && CONFIG="$FITTED" && echo "using probed config: $CONFIG"
fi

RUN_NAME=$(python -c "import sys;from gdcl.config import Config;print(Config.load(sys.argv[1]).run_name)" "$CONFIG")
RUNDIR="runs/$RUN_NAME"

has_stage gan   && run_stage 02_gan   python -m gdcl.engine.train_gan --config "$CONFIG"
has_stage synth && run_stage 03_synth python -m gdcl.engine.synthesize --config "$CONFIG" --gan "$RUNDIR/gan/gan.pt"
has_stage ssl   && run_stage 04_ssl   python -m gdcl.engine.pretrain --config "$CONFIG" --gan "$RUNDIR/gan/gan.pt" --bank "$RUNDIR/synth/bank.npz"
has_stage seg   && run_stage 05_ablation python run_ablation.py --config "$CONFIG" --gan "$RUNDIR/gan/gan.pt" --bank "$RUNDIR/synth/bank.npz" --arms $ARMS

# the previews are the fastest way to tell whether the generator is learning
# the joint image+mask distribution -- copy the latest few across
mkdir -p "$LOGDIR/previews"
ls -1t "$RUNDIR"/gan/preview_*.png 2>/dev/null | head -4 |
  xargs -r -I{} cp {} "$LOGDIR/previews/" 2>/dev/null

echo; echo "Done. Logs and previews are in $LOGDIR"
echo "Tell Claude to read them."
