$ErrorActionPreference = "SilentlyContinue"
$bin     = "A:\aimodel\llama\bin\llama-server.exe"
$teacher = "A:\aimodel\Qwen2.5-7B-Instruct-Q4_K_M.gguf"
$prompt  = "<|im_start|>user`nExplain how a neural network learns from data, in one detailed paragraph.<|im_end|>`n<|im_start|>assistant`n"
$body    = @{ prompt = $prompt; n_predict = 200; temperature = 0; cache_prompt = $false } | ConvertTo-Json
$out     = "A:\aimodel\bench_fa_results.txt"
Remove-Item $out -ErrorAction SilentlyContinue

function Run-Server($argList, $label) {
    $errlog = "A:\aimodel\srvfa_$label.err.log"
    Remove-Item $errlog -ErrorAction SilentlyContinue
    $proc = Start-Process -FilePath $bin -ArgumentList $argList -PassThru -WindowStyle Hidden `
              -RedirectStandardError $errlog -RedirectStandardOutput "A:\aimodel\srvfa_$label.out.log"
    for ($i = 0; $i -lt 120; $i++) { Start-Sleep 1; if (Select-String -Path $errlog -Pattern "listening" -Quiet) { break } }
    Start-Sleep 2
    $r = $null
    for ($try = 0; $try -lt 3 -and $r -eq $null; $try++) {
        try { $r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/completion" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 300 }
        catch { Start-Sleep 2 }
    }
    Stop-Process -Id $proc.Id -Force
    Start-Sleep 3
    return $r
}

"=== 7B FLASH-ATTENTION / KV-QUANT SPEED TEST ===" | Tee-Object $out

$a = Run-Server @("-m", $teacher, "-ngl", "99", "-c", "4096", "--host", "127.0.0.1", "--port", "8080") "plain"
if ($a) { "`n[PLAIN  -ngl 99 -c 4096]" | Tee-Object -Append $out; ("{0:N1} tok/s (n={1})" -f $a.timings.predicted_per_second, $a.timings.predicted_n) | Tee-Object -Append $out }

$c = Run-Server @("-m", $teacher, "-ngl", "99", "-c", "4096", "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "--host", "127.0.0.1", "--port", "8080") "fa"
if ($c) { "`n[FLASH-ATTN  -fa on -ctk q8_0 -ctv q8_0]" | Tee-Object -Append $out; ("{0:N1} tok/s (n={1})" -f $c.timings.predicted_per_second, $c.timings.predicted_n) | Tee-Object -Append $out }

if ($a -and $c) {
    $ap = [double]$a.timings.predicted_per_second; $cp = [double]$c.timings.predicted_per_second
    "`n=== SUMMARY ===" | Tee-Object -Append $out
    ("plain        : {0:N1} tok/s" -f $ap) | Tee-Object -Append $out
    ("flash-attn   : {0:N1} tok/s" -f $cp) | Tee-Object -Append $out
    ("change       : {0:N2}x" -f ($cp / $ap)) | Tee-Object -Append $out
}
"ALLDONE" | Tee-Object -Append $out
