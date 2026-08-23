# 実験の進捗を一目で見るためのスクリプト。
#   .\watch.ps1            現在走っている実験を自動で選ぶ
#   .\watch.ps1 -Log _ppo_combo.log   ログを明示する
#   .\watch.ps1 -Follow    30 秒ごとに更新し続ける (Ctrl+C で終了)
#
# ログには進捗バーの \r が大量に混ざっているので、素の tail だと読めない。
# ここでは \r を改行に直してから、意味のある行だけを拾う。
param(
    [string]$Log = "",
    [switch]$Follow
)

function Show-Progress([string]$path) {
    if (-not (Test-Path $path)) { Write-Host "ログが見つかりません: $path" -ForegroundColor Red; return }

    $lines = (Get-Content $path -Raw -Encoding UTF8) -replace "`r", "`n" -split "`n"
    $iters = $lines | Where-Object { $_ -match 'Iter \[\d+\] Phase \d+ \| Loss:' }
    $evals = $lines | Where-Object { $_ -match 'Eval Result|True Best' }
    $errs  = $lines | Where-Object { $_ -match 'Traceback|RuntimeError|MemoryError|allocate|Broken' }

    $running = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
                 Where-Object { $_.CommandLine -match 'rl_ppo_trainer' }).Count

    Write-Host ""
    Write-Host ("=== {0}  ({1}) ===" -f (Split-Path $path -Leaf), (Get-Date -Format "HH:mm:ss")) -ForegroundColor Cyan
    Write-Host ("完了イテレーション: {0}   実行中プロセス: {1}" -f $iters.Count, $running)

    if ($iters.Count -gt 0) {
        Write-Host "`n--- 直近 3 イテレーション ---" -ForegroundColor DarkGray
        $iters | Select-Object -Last 3 | ForEach-Object { Write-Host "  $_" }
    }

    if ($evals.Count -gt 0) {
        Write-Host "`n--- 評価 (600 半荘, 2.50 が SL と互角) ---" -ForegroundColor DarkGray
        $evals | ForEach-Object { Write-Host "  $_" }
    } else {
        Write-Host "`n(まだ評価点なし。25 イテレーションごと)" -ForegroundColor DarkGray
    }

    if ($errs.Count -gt 0) {
        Write-Host "`n--- 異常 ---" -ForegroundColor Red
        $errs | Select-Object -Last 5 | ForEach-Object { Write-Host "  $_" }
    }

    if ($running -eq 0 -and $iters.Count -gt 0) {
        Write-Host "`nプロセスは終了しています。" -ForegroundColor Yellow
    }
}

if (-not $Log) {
    # 一番新しく更新されたログを選ぶ
    $cand = Get-ChildItem "experiments/logs/_ppo_*.log","_ppo_*.log" -ErrorAction SilentlyContinue |
            Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $cand) { Write-Host "_ppo_*.log が見つかりません" -ForegroundColor Red; exit 1 }
    $Log = $cand.Name
}

if ($Follow) {
    while ($true) { Clear-Host; Show-Progress $Log; Start-Sleep -Seconds 30 }
} else {
    Show-Progress $Log
}
