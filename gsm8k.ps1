# GSM8K accuracy benchmark vs published Qwen2.5 scores.
$ErrorActionPreference = "SilentlyContinue"
$bin = "A:\aimodel\llama\bin\llama-server.exe"
$N   = 200   # problems

$models = @(
    @{ label = "3B Q4"; path = "A:\aimodel\Qwen2.5-3B-Instruct-Q4_K_M.gguf"; pub = "~79%" },
    @{ label = "7B Q4"; path = "A:\aimodel\Qwen2.5-7B-Instruct-Q4_K_M.gguf"; pub = "~85%" }
)

$all = Get-Content A:\aimodel\gsm8k_test.jsonl | Select-Object -First $N | ForEach-Object { $_ | ConvertFrom-Json }

function Gold($answer) { (($answer -split '####')[-1].Trim() -replace '[,$]', '') }
function Pred($text) {
    $t = $text -replace '[,$]', ''
    $nums = [regex]::Matches($t, '-?\d+(\.\d+)?') | ForEach-Object { $_.Value }
    if ($nums.Count) { return ($nums[-1] -replace '\.0+$', '') } else { return $null }
}

$out = "A:\aimodel\gsm8k_results.txt"
Remove-Item $out -ErrorAction SilentlyContinue
"=== GSM8K ($N problems, chain-of-thought, greedy) ===" | Tee-Object $out

foreach ($m in $models) {
    $errlog = "A:\aimodel\gsm_$($m.label -replace '[^a-zA-Z0-9]','').err.log"
    $proc = Start-Process -FilePath $bin -ArgumentList @("-m", $m.path, "-ngl", "99", "-c", "2048",
              "--host", "127.0.0.1", "--port", "8080") -PassThru -WindowStyle Hidden `
              -RedirectStandardError $errlog -RedirectStandardOutput "$errlog.out"
    for ($i = 0; $i -lt 120; $i++) { Start-Sleep 1; if (Select-String -Path $errlog -Pattern "listening" -Quiet) { break } }
    Start-Sleep 2

    $ok = 0; $done = 0
    foreach ($p in $all) {
        $gold = Gold $p.answer
        $prompt = "<|im_start|>system`nYou are a helpful assistant. Solve the math problem step by step, then end with 'The answer is <number>.'<|im_end|>`n<|im_start|>user`n$($p.question)<|im_end|>`n<|im_start|>assistant`n"
        $body = @{ prompt = $prompt; n_predict = 400; temperature = 0; cache_prompt = $false } | ConvertTo-Json
        $r = $null
        try { $r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/completion" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 180 } catch {}
        if ($r) { if ((Pred $r.content) -eq $gold) { $ok++ } }
        $done++
        if ($done % 50 -eq 0) { "  $($m.label): $done/$N done, $ok correct" | Tee-Object -Append $out }
    }
    Stop-Process -Id $proc.Id -Force; Start-Sleep 3
    $acc = [math]::Round(100 * $ok / $N, 1)
    ("{0,-8} GSM8K = {1,5}%   (published {2})" -f $m.label, $acc, $m.pub) | Tee-Object -Append $out
}
"ALLDONE" | Tee-Object -Append $out
