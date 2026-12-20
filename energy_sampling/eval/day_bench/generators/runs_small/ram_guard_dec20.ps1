# RAM guard for the day_bench CPU jobs (owner, 2026-12-20, after the 2026-12-19 21:04 machine crash): every 30 s reads
# free physical memory; below $MinGB it stops ONLY the day_bench processes (bash running clari_m_dec19.sh, cluster_samplers_dec20.sh, worker_v2.sh,
# fixes_dec19.sh or sampler_append.sh; python running eval.day_bench.*; clari.exe), writes what it stopped, and exits.
# Every 10 min it logs free memory and the working set of the day_bench processes. Exits on its own once none of those
# processes is left (the jobs finished) or after 30 h.   log: <P>/ram_guard_dec20.log
param([int]$MinGB = 8)
$log = 'C:\Users\mikem\Projects\mxt_gfn\gfn_diffusion\energy_sampling\artifacts\generator_scouting_oct19\small_dec17\ram_guard_dec20.log'
function Stamp($s) { Add-Content -Path $log -Value ("[{0}] {1}" -f (Get-Date -Format 'ddd HH:mm:ss'), $s) -Encoding utf8 }
function Mine {
    Get-CimInstance Win32_Process | Where-Object {
        $c = $_.CommandLine
        ($c -match 'clari_m_dec19\.sh|cluster_samplers_dec20\.sh|worker_v2\.sh|fixes_dec19\.sh|sampler_append\.sh' -and $_.Name -match 'bash') -or
        ($c -match 'eval\.day_bench\.' -and $_.Name -match 'python') -or ($_.Name -eq 'clari.exe')
    }
}
function FreeGB { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1) }
Stamp "ram guard: stop the day_bench jobs if free memory < $MinGB GB"
$t0 = Get-Date; $seen = $false; $i = 0
while (((Get-Date) - $t0).TotalHours -lt 30) {
    $free = FreeGB; $p = @(Mine)
    if ($p.Count -gt 0) { $seen = $true }
    if ($seen -and $p.Count -eq 0) { Stamp "no day_bench process left: guard exits"; exit 0 }
    if ($free -lt $MinGB) {
        Stamp ("free {0} GB < {1} GB: stopping {2} day_bench processes" -f $free, $MinGB, $p.Count)
        $p | Sort-Object { if ($_.Name -match 'bash') { 0 } else { 1 } } | ForEach-Object {
            Stamp ("  stop {0} {1}: {2}" -f $_.ProcessId, $_.Name, ($_.CommandLine -replace '\s+', ' ').Substring(0, [math]::Min(160, $_.CommandLine.Length)))
            try { Stop-Process -Id $_.ProcessId -Force -ErrorAction Stop } catch {}
        }
        exit 1
    }
    if ($i % 20 -eq 0) {
        $ws = ($p | ForEach-Object { (Get-Process -Id $_.ProcessId -ErrorAction SilentlyContinue).WorkingSet64 } | Measure-Object -Sum).Sum
        Stamp ("free {0} GB; day_bench processes {1}, working set {2} GB" -f $free, $p.Count, [math]::Round($ws / 1GB, 1))
    }
    $i++; Start-Sleep -Seconds 30
}
Stamp "30 h bound: guard exits"
