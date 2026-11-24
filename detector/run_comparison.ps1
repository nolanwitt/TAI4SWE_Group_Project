# Runs prompt v2 (zero-shot) then v2-fewshot on one split, in this window, outside Claude Code.
#   powershell -ExecutionPolicy Bypass -File run_comparison.ps1 -Split test
# Safe to close and rerun: each run resumes where it stopped.
param([ValidateSet("dev", "test")][string]$Split = "dev")
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
$py = "..\..\TAI4SE\.venv\Scripts\python.exe"
& $py run.py --name "v2_$Split" --prompt prompt_v2.md --split $Split
& $py run.py --name "v2fs_$Split" --prompt prompt_v2_fewshot.md --split $Split
Write-Host "`nBoth $Split runs finished. Tell Claude to compare them."
