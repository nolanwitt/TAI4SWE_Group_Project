# Week 3: the frozen detector on the two AIDev drift samples (data_pipeline/06_aidev_sample.py).
# ~1500 PRs each at ~5 s/PR: about 2 h per sample. Resumable: rerun the same command.
# Start llama-server first (RUN_ENV.md), then from any folder:
#   powershell -ExecutionPolicy Bypass -File $HOME\git\school\TAI4SWE_Group_Project\detector\run_aidev.ps1
$env:PYTHONIOENCODING = "utf-8"
Set-Location $PSScriptRoot
$py = "..\..\TAI4SE\.venv\Scripts\python.exe"
foreach ($name in "before", "after") {
    & $py run.py --name "aidev_$name" --data "..\data\aidev_$name.jsonl"
    if ($LASTEXITCODE -ne 0) {
        Write-Host "aidev_$name stopped early (exit $LASTEXITCODE). Rerun this script to resume." -ForegroundColor Red
        exit $LASTEXITCODE
    }
}
