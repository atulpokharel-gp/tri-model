$ErrorActionPreference = "SilentlyContinue"
$bin     = "A:\aimodel\llama\bin\llama-server.exe"
$teacher = "A:\aimodel\teacher.Q4_K_M.gguf"
$student = "A:\aimodel\distilled-student.Q4_K_M.gguf"
$prompt  = "<|im_start|>user`nExplain how a neural network learns from data, in one detailed paragraph.<|im_end|>`n<|im_start|>assistant`n"
$body    = @{ prompt = $prompt; n_predict = 200; temperature = 0; cache_prompt = $false } | ConvertTo-Json
$out     = "A:\aimodel\bench_results.txt"
Remove-Item $out -ErrorAction SilentlyContinue

function Run-Server($argList, $label) {
    $errlog = "A:\aimodel\srv_$label.err.log"
    Remove-Item $errlog -ErrorAction SilentlyContinue
    $proc = Start-Process -FilePath $bin -ArgumentList $argList -PassThru -WindowStyle Hidden `
              -RedirectStandardError $errlog -RedirectStandardOutput "A:\aimodel\srv_$label.out.log"
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep 1
        if (Select-String -Path $errlog -Pattern "listening" -Quiet) { break }
    }
    Start-Sleep 2
    $r = $null
    for ($try = 0; $try -lt 3 -and $r -eq $null; $try++) {
        try {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/completion" -Method Post `
                   -Body $body -ContentType "application/json" -TimeoutSec 180
        } catch { Start-Sleep 2 }
    }
    Stop-Process -Id $proc.Id -Force
    Start-Sleep 3
    return $r
}

"=== SPECULATIVE DECODING BENCHMARK (teacher 1.5B Q4_K_M) ===" | Tee-Object $out

$b = Run-Server @("-m", $teacher, "-ngl", "99", "--host", "127.0.0.1", "--port", "8080") "baseline"
if ($b) {
    "`n[BASELINE  teacher alone]" | Tee-Object -Append $out
    ($b.timings | ConvertTo-Json -Compress) | Tee-Object -Append $out
}

$s = Run-Server @("-m", $teacher, "-md", $student, "-ngl", "99", "--spec-draft-n-max", "10",
                  "--spec-draft-n-min", "1", "--host", "127.0.0.1", "--port", "8080") "spec"
if ($s) {
    "`n[SPECULATIVE  student drafts 10 -> teacher verifies]" | Tee-Object -Append $out
    ($s.timings | ConvertTo-Json -Compress) | Tee-Object -Append $out
}

if ($b -and $s) {
    $bp = [double]$b.timings.predicted_per_second
    $sp = [double]$s.timings.predicted_per_second
    "`n=== SUMMARY ===" | Tee-Object -Append $out
    ("baseline    : {0:N1} tok/s" -f $bp) | Tee-Object -Append $out
    ("speculative : {0:N1} tok/s" -f $sp) | Tee-Object -Append $out
    ("speedup     : {0:N2}x" -f ($sp / $bp)) | Tee-Object -Append $out
}
"ALLDONE" | Tee-Object -Append $out
