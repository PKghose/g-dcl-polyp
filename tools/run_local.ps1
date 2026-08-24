# Run the pipeline on Windows and mirror every log into the connected folder,
# so Claude can read progress and diagnose failures without copy-paste.
#
#   powershell -ExecutionPolicy Bypass -File tools\run_local.ps1
#
# Edit $Config and $Stages below. Logs land in <Cloude>\runs_logs\.

$ErrorActionPreference = "Continue"

# ---- edit these ---------------------------------------------------------- #
$Config  = "configs\polyp_4gb.yaml"
$Shared  = "$env:USERPROFILE\Desktop\Cloude"      # the folder Claude can read
$Stages  = @("probe", "gan", "synth", "ssl", "seg")
$Arms    = "no-pretrain simclr+DA gdcl gdcl-style-split-0"
# -------------------------------------------------------------------------- #

$LogDir = Join-Path $Shared "runs_logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null

# reduces fragmentation on long runs; matters most on small cards
$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Run-Stage($name, $cmd) {
    $log = Join-Path $LogDir "$name.log"
    Write-Host ""
    Write-Host "=== $name ===" -ForegroundColor Cyan
    Write-Host "log -> $log"
    "### $name started $(Get-Date -Format o)" | Out-File $log -Encoding utf8
    "### command: $cmd" | Out-File $log -Append -Encoding utf8
    # 2>&1 so tracebacks and OOM messages reach the log, not just the console
    Invoke-Expression "$cmd 2>&1" | Tee-Object -FilePath $log -Append
    $code = $LASTEXITCODE
    "### $name exited $code at $(Get-Date -Format o)" |
        Out-File $log -Append -Encoding utf8
    if ($code -ne 0) {
        Write-Host "$name FAILED (exit $code) -- see $log" -ForegroundColor Red
    }
    return $code
}

Write-Host "GPU check:" -ForegroundColor Cyan
$gpuLog = Join-Path $LogDir "00_env.log"
"### env $(Get-Date -Format o)" | Out-File $gpuLog -Encoding utf8
nvidia-smi 2>&1 | Tee-Object -FilePath $gpuLog -Append
python -c "import torch;print('torch',torch.__version__);print('cuda',torch.cuda.is_available());print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO CUDA')" 2>&1 |
    Tee-Object -FilePath $gpuLog -Append

$Fitted = $Config -replace '\.yaml$', '_fitted.yaml'

if ($Stages -contains "probe") {
    Run-Stage "01_probe" "python tools\fit_gpu.py --config $Config --out $Fitted"
    if (Test-Path $Fitted) {
        $Config = $Fitted
        Write-Host "using probed config: $Config" -ForegroundColor Green
    }
}

# read run_name out of the config so the checkpoint paths below are right
$RunName = python -c "import sys;from gdcl.config import Config;print(Config.load(sys.argv[1]).run_name)" $Config
$RunDir  = "runs\$RunName"

if ($Stages -contains "gan")   { Run-Stage "02_gan"   "python -m gdcl.engine.train_gan --config $Config" }
if ($Stages -contains "synth") { Run-Stage "03_synth" "python -m gdcl.engine.synthesize --config $Config --gan $RunDir\gan\gan.pt" }
if ($Stages -contains "ssl")   { Run-Stage "04_ssl"   "python -m gdcl.engine.pretrain --config $Config --gan $RunDir\gan\gan.pt --bank $RunDir\synth\bank.npz" }
if ($Stages -contains "seg")   { Run-Stage "05_ablation" "python run_ablation.py --config $Config --gan $RunDir\gan\gan.pt --bank $RunDir\synth\bank.npz --arms $Arms" }

# copy the GAN previews over too -- they are the fastest way to tell whether
# the generator is learning the joint image+mask distribution
$prev = Join-Path $LogDir "previews"
New-Item -ItemType Directory -Force -Path $prev | Out-Null
Get-ChildItem "$RunDir\gan\preview_*.png" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime | Select-Object -Last 4 |
    Copy-Item -Destination $prev -Force

Write-Host ""
Write-Host "Done. Logs and previews are in $LogDir" -ForegroundColor Green
Write-Host "Tell Claude to read them." -ForegroundColor Green
