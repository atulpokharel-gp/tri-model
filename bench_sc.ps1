# Self-consistency: sample K reasoning paths, majority-vote the answer. No training.
$ErrorActionPreference = "SilentlyContinue"
$bin = "A:\aimodel\llama\bin\llama-server.exe"
$K   = 5

$models = @(
    @{ label = "0.5B distilled"; path = "A:\aimodel\distilled-student.Q4_K_M.gguf" },
    @{ label = "3B";             path = "A:\aimodel\Qwen2.5-3B-Instruct-Q4_K_M.gguf" }
)

# numeric reasoning questions (clean to vote on)
$quiz = @(
    @{ q = "What is 47 times 38?";                                        a = "1786" },
    @{ q = "What is 63 times 29?";                                        a = "1827" },
    @{ q = "What is 15 percent of 200?";                                  a = "30"   },
    @{ q = "A train travels 60 km in 2 hours. What is its speed in km/h?";a = "30"   },
    @{ q = "What is the next number in the sequence 2, 4, 8, 16?";        a = "32"   },
    @{ q = "What is 7 times 8 plus 12?";                                  a = "68"   },
    @{ q = "What is 256 divided by 4?";                                   a = "64"   },
    @{ q = "What is the sum of the first 5 positive integers?";           a = "15"   }
)

function Ask($temp, $seed, $q) {
    $prompt = "<|im_start|>user`n$q Think step by step, then end with the final answer as a number on its own line.<|im_end|>`n<|im_start|>assistant`n"
    $body = @{ prompt = $prompt; n_predict = 220; temperature = $temp; seed = $seed; cache_prompt = $false } | ConvertTo-Json
    try { $r = Invoke-RestMethod -Uri "http://127.0.0.1:8080/completion" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 120 } catch { return $null }
    $nums = [regex]::Matches($r.content, '-?\d+') | ForEach-Object { $_.Value }
    if ($nums.Count) { return $nums[-1] } else { return $null }   # last number = the answer
}

$out = "A:\aimodel\sc_results.txt"
Remove-Item $out -ErrorAction SilentlyContinue
"=== SELF-CONSISTENCY (greedy vs majority-vote of $K samples) ===" | Tee-Object $out

foreach ($m in $models) {
    $errlog = "A:\aimodel\sc_$($m.label -replace '[^a-zA-Z0-9]','').err.log"
    $proc = Start-Process -FilePath $bin -ArgumentList @("-m", $m.path, "-ngl", "99", "-c", "2048",
              "--host", "127.0.0.1", "--port", "8080") -PassThru -WindowStyle Hidden `
              -RedirectStandardError $errlog -RedirectStandardOutput "$errlog.out"
    for ($i = 0; $i -lt 120; $i++) { Start-Sleep 1; if (Select-String -Path $errlog -Pattern "listening" -Quiet) { break } }
    Start-Sleep 2

    $greedyOK = 0; $scOK = 0
    foreach ($item in $quiz) {
        # greedy: single deterministic answer
        $g = Ask 0 1 $item.q
        if ($g -eq $item.a) { $greedyOK++ }
        # self-consistency: K sampled answers, majority vote
        $votes = @()
        for ($s = 1; $s -le $K; $s++) { $v = Ask 0.7 $s $item.q; if ($v) { $votes += $v } }
        $winner = ($votes | Group-Object | Sort-Object Count -Descending | Select-Object -First 1).Name
        if ($winner -eq $item.a) { $scOK++ }
    }
    Stop-Process -Id $proc.Id -Force; Start-Sleep 3
    $n = $quiz.Count
    ("{0,-16} greedy {1,3}%   self-consistency@{2} {3,3}%" -f $m.label,
        [math]::Round(100*$greedyOK/$n), $K, [math]::Round(100*$scOK/$n)) | Tee-Object -Append $out
}
"ALLDONE" | Tee-Object -Append $out
