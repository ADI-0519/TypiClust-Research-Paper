$ErrorActionPreference = 'Stop'
$timer = [Diagnostics.Stopwatch]::StartNew()
$planPath = Join-Path $PSScriptRoot 'plan.json'
$scriptPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../../../research/local8/downstream.py'))
$plan = Get-Content -LiteralPath $planPath -Raw | ConvertFrom-Json
$python = [IO.Path]::GetFullPath($plan.main_python)
$nativeExecutable = [IO.Path]::GetFullPath($plan.native_python)
$nonce = [Guid]::NewGuid().ToString('N')
$runRoot = Join-Path $PSScriptRoot ('runs/' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ') + '-' + $nonce.Substring(0,8))
New-Item -ItemType Directory -Path $runRoot -ErrorAction Stop | Out-Null
$utf8 = New-Object Text.UTF8Encoding($false)
$planHash = (Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant()
$scriptHash = (Get-FileHash -LiteralPath $scriptPath -Algorithm SHA256).Hash.ToLowerInvariant()
$receiptPath = Join-Path $runRoot 'owner_receipt.json'
$identityPath = Join-Path $runRoot 'worker_identity.json'
$bindingPath = Join-Path $runRoot 'owner_binding.json'
$receipt = [ordered]@{
    schema = 'owned-bounded-frozen1nn-development-replay-v1'
    status = 'starting'
    launch_nonce = $nonce
    started_at_utc = [DateTime]::UtcNow.ToString('o')
    plan_sha256 = $planHash
    worker_sha256 = $scriptHash
    output = $runRoot
    termination_deadline_seconds = 140
    total_envelope_seconds = 150
    affinity_events = @()
    no_automatic_retry = $true
}
$stub = $null
$native = $null
$bound = $false

function Save-Receipt {
    $receipt.elapsed_seconds = $timer.Elapsed.TotalSeconds
    [IO.File]::WriteAllText($receiptPath, ($receipt | ConvertTo-Json -Depth 8), $utf8)
}

function Stop-OwnedPython {
    # Objects retain handles obtained after exact executable/parent/command/birth checks.
    # Stop the native worker FIRST; the .venv launcher alone is not the workload.
    foreach ($owned in @($native, $stub)) {
        if ($null -ne $owned) {
            try {
                if (-not $owned.HasExited) { $owned.Kill() }
                [void]$owned.WaitForExit(1000)
            } catch {
                $receipt.cleanup_error = $_.Exception.Message
            }
        }
    }
}

try {
    if ([int]$plan.resources.terminate_worker_at_total_seconds -ne 140 -or
        [int]$plan.resources.total_envelope_seconds -ne 150 -or
        [int]$plan.resources.owned_native_affinity_mask -ne 255) {
        throw 'The fixed time/affinity contract differs from this owner wrapper'
    }
    if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath $nativeExecutable)) {
        throw 'The configured .venv launcher or native interpreter is missing'
    }
    # Process-local environment only; no service, registry or system configuration is changed.
    $env:PYTHONDONTWRITEBYTECODE = '1'
    $env:OPENBLAS_NUM_THREADS = '8'
    $env:OMP_NUM_THREADS = '8'
    $env:MKL_NUM_THREADS = '8'
    $env:NUMEXPR_NUM_THREADS = '8'
    $arguments = @('-u', '-B', ('"' + $scriptPath + '"'), '--plan', ('"' + $planPath + '"'),
                   '--output', ('"' + $runRoot + '"'), '--launch-nonce', $nonce)
    $launchUtc = [DateTime]::UtcNow
    $stub = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $runRoot 'stdout.txt') -RedirectStandardError (Join-Path $runRoot 'stderr.txt')
    [void]$stub.Handle
    $receipt.stub_pid = $stub.Id
    $receipt.stub_birth_utc = $stub.StartTime.ToUniversalTime().ToString('o')
    $receipt.status = 'waiting_for_exact_native_binding'
    Save-Receipt
    while ($true) {
        if ($timer.Elapsed.TotalSeconds -ge 140) {
            $receipt.status = 'stopped_fixed_external_deadline'
            Stop-OwnedPython
            break
        }
        if ($null -eq $native) {
            $matches = @(Get-CimInstance Win32_Process -OperationTimeoutSec 2 -Filter ('ParentProcessId = ' + $stub.Id) | Where-Object {
                $_.ExecutablePath -and
                ([IO.Path]::GetFullPath($_.ExecutablePath) -ieq $nativeExecutable) -and
                $_.CommandLine -and
                ($_.CommandLine -match [regex]::Escape($scriptPath)) -and
                ($_.CommandLine -match [regex]::Escape($nonce))
            })
            if ($matches.Count -gt 1) { throw 'Ambiguous native child identity' }
            if ($matches.Count -eq 1) {
                $candidate = [Diagnostics.Process]::GetProcessById([int]$matches[0].ProcessId)
                [void]$candidate.Handle
                if ($candidate.StartTime.ToUniversalTime() -lt $launchUtc.AddSeconds(-1)) {
                    throw 'Native worker predates this owned launch'
                }
                # WMI dates retain microseconds; the retained handle must match that row.
                $birthDeltaTicks = [Math]::Abs(($candidate.StartTime.ToUniversalTime() - $matches[0].CreationDate.ToUniversalTime()).Ticks)
                if ($birthDeltaTicks -gt 10) {
                    $candidate.Dispose()
                    throw 'Native process birth differs from the exact matching CIM row'
                }
                $native = $candidate
                $receipt.native_pid = $native.Id
                $receipt.native_birth_filetime = $native.StartTime.ToUniversalTime().ToFileTimeUtc().ToString()
                $receipt.native_executable = $nativeExecutable
                $receipt.native_command_line = $matches[0].CommandLine
                Save-Receipt
            }
        }
        if ($null -ne $native -and -not $bound -and (Test-Path -LiteralPath $identityPath)) {
            $identity = Get-Content -LiteralPath $identityPath -Raw | ConvertFrom-Json
            if ([int]$identity.pid -ne $native.Id -or [int]$identity.parent_pid -ne $stub.Id -or
                $identity.launch_nonce -ne $nonce -or $identity.worker_sha256 -ne $scriptHash -or
                $identity.plan_sha256 -ne $planHash -or
                ([IO.Path]::GetFullPath($identity.script) -ine $scriptPath) -or
                ([IO.Path]::GetFullPath($identity.sys_executable) -ine $python) -or
                ([IO.Path]::GetFullPath($identity.sys_prefix) -ine [IO.Path]::GetFullPath($plan.main_prefix))) {
                throw 'Readable native identity does not match the exact owned launch'
            }
            $initialMask = $native.ProcessorAffinity.ToInt64()
            $native.ProcessorAffinity = [IntPtr]255
            $native.Refresh()
            if ($native.ProcessorAffinity.ToInt64() -ne 255) { throw 'Cannot attest eight owned logical CPUs' }
            $receipt.affinity_events += [ordered]@{utc=[DateTime]::UtcNow.ToString('o'); before=$initialMask; after=255; reason='bind_before_heavy_work'}
            $binding = [ordered]@{pid=$native.Id; birth_filetime=[string]$receipt.native_birth_filetime; launch_nonce=$nonce; worker_sha256=$scriptHash; plan_sha256=$planHash; affinity_mask=255; bound_at_utc=[DateTime]::UtcNow.ToString('o')}
            $bindingTemporary = $bindingPath + '.temporary'
            [IO.File]::WriteAllText($bindingTemporary, ($binding | ConvertTo-Json -Depth 4), $utf8)
            [IO.File]::Move($bindingTemporary, $bindingPath)
            $bound = $true
            $receipt.status = 'running_bound_native_worker'
            Save-Receipt
        }
        if ($bound) {
            if ($native.HasExited) {
                [void]$stub.WaitForExit(1000)
                $receipt.native_exit_code = $native.ExitCode
                $resultPath = Join-Path $runRoot 'results.json'
                if ($native.ExitCode -eq 0 -and (Test-Path -LiteralPath $resultPath) -and
                    ((Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json).status -eq 'complete_m512_downstream_replay')) {
                    $receipt.status = 'complete_m512_downstream_replay'
                } else {
                    $receipt.status = 'failed_or_incomplete_no_go'
                }
                break
            }
            $native.Refresh()
            try { $receipt.sampled_process_peak_working_set_bytes = [Math]::Max([long]$receipt.sampled_process_peak_working_set_bytes,[long]$native.PeakWorkingSet64) } catch { $receipt.memory_telemetry_error = $_.Exception.Message }
            $mask = $native.ProcessorAffinity.ToInt64()
            if ($mask -ne 255) {
                $native.ProcessorAffinity = [IntPtr]255
                $native.Refresh()
                if ($native.ProcessorAffinity.ToInt64() -ne 255) { throw 'Owned affinity restoration failed' }
                $receipt.affinity_events += [ordered]@{utc=[DateTime]::UtcNow.ToString('o'); before=$mask; after=255; reason='maintain_owned_worker_allocation'}
                Save-Receipt
            }
        } elseif ($timer.Elapsed.TotalSeconds -gt 20) {
            throw 'Exact native worker binding failed before the startup deadline'
        } elseif ($stub.HasExited -and $null -eq $native) {
            throw 'The .venv launcher exited before a native worker could be bound'
        }
        Start-Sleep -Milliseconds 200
    }
} catch {
    $receipt.status = 'owner_guard_failed_no_go'
    $receipt.error = $_.Exception.Message
    Stop-OwnedPython
} finally {
    if ($null -ne $native -and -not $native.HasExited) { Stop-OwnedPython }
    if ($null -ne $stub -and -not $stub.HasExited) { Stop-OwnedPython }
    $receipt.finished_at_utc = [DateTime]::UtcNow.ToString('o')
    $receipt.native_exited = ($null -eq $native -or $native.HasExited)
    $receipt.stub_exited = ($null -eq $stub -or $stub.HasExited)
    Save-Receipt
}
Write-Output ($receipt | ConvertTo-Json -Depth 8)
if ($receipt.status -ne 'complete_m512_downstream_replay') { exit 1 }
