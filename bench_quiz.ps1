# Speed + accuracy head-to-head across models via llama-server.
$ErrorActionPreference = "SilentlyContinue"
$bin = "A:\aimodel\llama\bin\llama-server.exe"

# model label -> gguf path
$models = @(
    @{ label = "0.5B distilled Q4"; path = "A:\aimodel\distilled-student.Q4_K_M.gguf" },
    @{ label = "3B Q4";             path = "A:\aimodel\Qwen2.5-3B-Instruct-Q4_K_M.gguf" },
    @{ label = "7B Q4";             path = "A:\aimodel\Qwen2.5-7B-Instruct-Q4_K_M.gguf" }
)

# question, expected answer (numeric or keyword substring, case-insensitive)
$quiz = @(
    @{ q = "What is 47 times 38? Reply with only the number.";                 a = "1786" },
    @{ q = "What is 1000 minus 347? Reply with only the number.";              a = "653"  },
    @{ q = "A train travels 60 km in 2 hours. Speed in km/h? Number only.";    a = "30"   },
    @{ q = "Next number in the sequence 2, 4, 8, 16, ? Number only.";          a = "32"   },
    @{ q = "What is the capital of Japan? One word.";                          a = "tokyo" },
    @{ q = "Who wrote Romeo and Juliet? Last name only.";                      a = "shakespeare" },
    @{ q = "Chemical symbol for gold? Symbol only.";                           a = "au"   },
    @{ q = "How many continents are there? Number only.";                      a = "7"    }
)

$out = "A:\aimodel\quiz_results.txt"
Remove-Item $out -ErrorAction SilentlyContinue
"=== SPEED + ACCURACY HEAD-TO-HEAD ===" | Tee-Object $out

foreach ($m in $models) {
    if (-not (Test-Path $m.path)) { "SKIP $($m.label): file missing" | Tee-Object -Append $out; continue }
    $errlog = "A:\aimodel\quiz_$($m.label -replace '[^a-zA-Z0-9]','').err.log"
    $proc = Start-Process -FilePath $bin -ArgumentList @("-m", $m.path, "-ngl", "99", "-c", "2048",
              "--host", "127.0.0.1", "--port", "8080") -PassThru -WindowStyle Hidden `
              -RedirectStandardError $errlog -RedirectStandardOutput "$errlog.out"
    for ($i = 0; $i -lt 120; $i++) { Start-Sleep 1; if (Select-String -Path $errlog -Pattern "listening" -Quiet) { break } }
    Start-Sleep 2

    $correct = 0; $speeds = @()
    foreach ($item in $quiz) {
        $prompt = "<|im_start|>user`n$($item.q)<|im_end|>`n<|im_start|>assistant`n"
        $body = @{ prompt = $prompt; n_predict = 160; temperature = 0; cache_prompt = $false } | ConvertTo-Json
        $r = $null
        try { $r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/completion" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 120 } catch {}
        if ($r) {
            $ans = ($r.content).ToLower()
            $exp = $item.a.ToLower()
            $hit = $false
            if ($exp -match '^\d+$') {
                $nums = [regex]::Matches($ans, '\d+') | ForEach-Object { $_.Value }
                if ($nums -contains $exp) { $hit = $true }
            } elseif ($ans -like "*$exp*") { $hit = $true }
            if ($hit) { $correct++ }
            $speeds += [double]$r.timings.predicted_per_second
        }
    }
    Stop-Process -Id $proc.Id -Force; Start-Sleep 3
    $acc = [math]::Round(100 * $correct / $quiz.Count, 0)
    $avgspeed = if ($speeds.Count) { [math]::Round(($speeds | Measure-Object -Average).Average, 1) } else { 0 }
    ("{0,-20} accuracy {1,3}%   speed {2,6} tok/s" -f $m.label, $acc, $avgspeed) | Tee-Object -Append $out
}
"ALLDONE" | Tee-Object -Append $out
