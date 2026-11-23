# Keep running fetch_transcripts.py until every transcript is fetched.
#
#   exit 0  -> finished (nothing left to fetch): the loop stops
#   exit 1  -> YouTube blocked us: wait, then resume where it left off
#   exit 2  -> setup error (missing file / package): the loop stops
#
# Usage (from the repo root):
#   powershell -ExecutionPolicy Bypass -File scripts\transcript_loop.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\transcript_loop.ps1 -WaitMinutes 90 -Delay 12
#   powershell -ExecutionPolicy Bypass -File scripts\transcript_loop.ps1 -AllYoutube
#
# Run it in its own window and leave it open. Ctrl+C stops it. Progress is saved
# after every video, so stopping loses nothing.

param(
    [int]$WaitMinutes = 60,      # first pause after a block; doubles while runs make no progress
    [int]$MaxWaitMinutes = 360,  # cap for that doubling
    [double]$Delay = 8.0,        # seconds between requests (higher = fewer blocks)
    [switch]$AllYoutube
)

$repo = Split-Path -Parent $PSScriptRoot
$py = Join-Path $repo ".venv\Scripts\python.exe"
$script = Join-Path $repo "scripts\fetch_transcripts.py"
$logDir = Join-Path $repo "output_classified\transcripts"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$log = Join-Path $logDir "transcript_loop.log"

function Write-Log([string]$msg) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $msg
    Write-Host $line
    Add-Content -Path $log -Value $line
}

$extra = @()
if ($AllYoutube) { $extra += "--all-youtube" }

$outFile = Join-Path $logDir "youtube_transcripts.jsonl"
function Count-Rows {
    if (Test-Path $outFile) { return @(Get-Content $outFile).Count } else { return 0 }
}

$attempt = 0
$wait = $WaitMinutes
while ($true) {
    $attempt++
    $before = Count-Rows
    Write-Log "run $attempt starting (delay $Delay s)"
    & $py $script --delay $Delay @extra
    $code = $LASTEXITCODE
    $gained = (Count-Rows) - $before
    Write-Log "run $attempt exit code $code, $gained new rows"

    if ($code -eq 0) { Write-Log "all done"; break }
    if ($code -ne 1) { Write-Log "setup error, stopping"; break }

    # Blocked. If the run got somewhere, go back to the base wait; if it was
    # blocked almost immediately, back off further so we stop extending the block.
    if ($gained -ge 25) { $wait = $WaitMinutes } else { $wait = [Math]::Min($wait * 2, $MaxWaitMinutes) }
    Write-Log "blocked, waiting $wait min"
    Start-Sleep -Seconds ($wait * 60)
}
