# 从 Windows 安全日志检查测试文件读取，仅留下进程、账户、路径和时间。
[CmdletBinding()]
param(
    [ValidateSet('Arm','Scan','Watch','Allow','PolicyStatus','SelfTest')][string]$Mode = 'Scan',
    [string]$TestRoot = 'D:\EM-WSP-V030-Data\test-private\test_isolated',
    [string]$StateDirectory = 'D:\EM-WSP-V030-Data\read-audit',
    [string[]]$ExtraFile = @(),
    [switch]$EnableFileSystemAudit,
    [int]$ReaderPid,
    [ValidateRange(1,60)][int]$Minutes = 10,
    [string]$Reason,
    [ValidateRange(2,300)][int]$IntervalSeconds = 10
)

$ErrorActionPreference = 'Stop'
$auditId = '{0CCE921D-69AE-11D9-BED3-505054503030}'
$root = [IO.Path]::GetFullPath($TestRoot).TrimEnd('\')
$stateRoot = [IO.Path]::GetFullPath($StateDirectory).TrimEnd('\')
if ($stateRoot -eq $root -or $stateRoot.StartsWith("$root\", [StringComparison]::OrdinalIgnoreCase)) {
    throw '监测状态目录必须在测试目录之外。'
}
$statePath = Join-Path $stateRoot 'monitor-state.json'
$ledgerPath = Join-Path $stateRoot 'approved-readers.jsonl'
$alertsPath = Join-Path $stateRoot 'alerts.jsonl'
$lockPath = Join-Path $stateRoot 'monitor.lock'
$utf8 = [Text.UTF8Encoding]::new($false)

function Convert-ReadEvent($Event, $Config) {
    if ($Event.Id -ne 4663) { return }
    $fields = @{}
    foreach ($field in ([xml]$Event.ToXml()).Event.EventData.Data) {
        $fields[$field.Name] = [string]$field.InnerText
    }
    if ($fields.ObjectType -ne 'File' -or $fields.AccessMask -notmatch '^0x[0-9a-f]+$' -or
        ([Convert]::ToUInt32($fields.AccessMask.Substring(2), 16) -band 1) -eq 0) { return }
    if (-not $fields.ObjectName -or -not [IO.Path]::IsPathRooted($fields.ObjectName)) { return }
    $name = [IO.Path]::GetFullPath($fields.ObjectName)
    $underRoot = $name.StartsWith("$($Config.root)\", [StringComparison]::OrdinalIgnoreCase)
    if ($Config.extra_files -notcontains $name -and
        (-not $underRoot -or [IO.Path]::GetExtension($name) -notin @('.json','.jsonl','.zip'))) { return }
    $reader = if ($fields.ProcessId -match '^0x[0-9a-f]+$') { [Convert]::ToUInt64($fields.ProcessId.Substring(2), 16) } else { 0 }
    [pscustomobject]@{ record_id = [long]$Event.RecordId; time_utc = $Event.TimeCreated.ToUniversalTime().ToString('o')
        file = $name; account_sid = $fields.SubjectUserSid; executable = $fields.ProcessName; pid = $reader }
}

function Test-ApprovedRead($Read, $Permissions) {
    $time = [datetimeoffset]::Parse($Read.time_utc)
    foreach ($rule in $Permissions) {
        if ($Read.pid -eq $rule.pid -and $Read.account_sid -eq $rule.account_sid -and
            $Read.executable -eq $rule.executable -and $time -ge [datetimeoffset]::Parse($rule.from_utc) -and
            $time -lt [datetimeoffset]::Parse($rule.until_utc)) { return $true }
    }
    return $false
}

function Get-AuditEvents([long]$After, [long]$Through) {
    if ($After -ge $Through) { return }
    $filter = "*[System[(EventID=4663 or EventID=1102) and EventRecordID > $After and EventRecordID <= $Through]]"
    try { Get-WinEvent -LogName Security -FilterXPath $filter -Oldest -ErrorAction Stop }
    catch { if ($_.FullyQualifiedErrorId -notlike 'NoMatchingEventsFound*') { throw } }
}

function Initialize-AuditPolicyReader {
    if ('EmWspAuditPolicy' -as [type]) { return }
    # 直接读取系统策略的数值标记，避免依赖 auditpol 的本地化报表格式。
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class EmWspAuditPolicy
{
    [StructLayout(LayoutKind.Sequential)]
    private struct PolicyInformation
    {
        public Guid AuditSubCategoryGuid;
        public uint AuditingInformation;
        public Guid AuditCategoryGuid;
    }

    [DllImport("advapi32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.U1)]
    private static extern bool AuditQuerySystemPolicy(ref Guid subCategory, uint count, out IntPtr buffer);

    [DllImport("advapi32.dll")]
    private static extern void AuditFree(IntPtr buffer);

    public static uint Query(Guid subCategory)
    {
        IntPtr buffer;
        if (!AuditQuerySystemPolicy(ref subCategory, 1, out buffer))
        {
            throw new Win32Exception(Marshal.GetLastWin32Error());
        }
        try
        {
            PolicyInformation data = (PolicyInformation)Marshal.PtrToStructure(buffer, typeof(PolicyInformation));
            if (data.AuditSubCategoryGuid != subCategory)
                throw new InvalidOperationException("Unexpected audit subcategory returned by Windows.");
            return data.AuditingInformation;
        }
        finally
        {
            AuditFree(buffer);
        }
    }
}
'@
}

function Get-FileAuditFlags {
    Initialize-AuditPolicyReader
    try {
        return [EmWspAuditPolicy]::Query([Guid]$auditId)
    } catch {
        $native = $_.Exception.GetBaseException()
        if ($native -is [ComponentModel.Win32Exception]) {
            throw "读取 Windows 文件审计策略失败（Win32 $($native.NativeErrorCode)）：$($native.Message)"
        }
        throw
    }
}

function Test-FileAuditEnabled {
    return ((Get-FileAuditFlags) -band 1) -ne 0
}

function Add-ReadAuditRule([string]$Path, [bool]$Directory) {
    $acl = Get-Acl -LiteralPath $Path -Audit
    $inheritance = if ($Directory) { [Security.AccessControl.InheritanceFlags]'ContainerInherit,ObjectInherit' }
        else { [Security.AccessControl.InheritanceFlags]::None }
    $rule = [Security.AccessControl.FileSystemAuditRule]::new(
        [Security.Principal.SecurityIdentifier]::new('S-1-1-0'), [Security.AccessControl.FileSystemRights]::ReadData,
        $inheritance, [Security.AccessControl.PropagationFlags]::None, [Security.AccessControl.AuditFlags]::Success
    )
    $acl.AddAuditRule($rule)
    Set-Acl -LiteralPath $Path -AclObject $acl
}

function Write-State($State) {
    $temp = "$statePath.$([guid]::NewGuid().ToString('N')).tmp"
    [IO.File]::WriteAllText($temp, ($State | ConvertTo-Json -Depth 5 -Compress), $utf8)
    try {
        if ([IO.File]::Exists($statePath)) { [IO.File]::Replace($temp, $statePath, [NullString]::Value) }
        else { [IO.File]::Move($temp, $statePath) }
    } finally {
        if ([IO.File]::Exists($temp)) { [IO.File]::Delete($temp) }
    }
}

if ($Mode -eq 'SelfTest') {
    Initialize-AuditPolicyReader
    $ev = [pscustomobject]@{ Id=4663; RecordId=22; TimeCreated=[datetime]'2026-12-01T10:00:00Z'
        Xml='<Event><EventData><Data Name="ObjectType">File</Data><Data Name="AccessMask">0x1</Data><Data Name="ObjectName">D:\fixture\sample.jsonl</Data><Data Name="SubjectUserSid">S-1-5-21-1</Data><Data Name="ProcessName">C:\fixture\reader.exe</Data><Data Name="ProcessId">0x334</Data></EventData></Event>' }
    $ev | Add-Member -MemberType ScriptMethod -Name ToXml -Value { $this.Xml }
    $config = @{root='D:\fixture'; extra_files=@('C:\fixture\copy.zip')}
    $rule = @{pid=820; account_sid='S-1-5-21-1'; executable='C:\fixture\reader.exe'
        from_utc='2026-12-01T09:55:00Z'; until_utc='2026-12-01T10:05:00Z'}
    $read = Convert-ReadEvent $ev $config
    if (-not $read -or -not (Test-ApprovedRead $read @($rule))) { throw '授权读取分类失败。' }
    $rule.pid = 821
    if (Test-ApprovedRead $read @($rule)) { throw '未授权进程被放行。' }
    $rule.pid = 820
    $rule.until_utc = '2026-12-01T10:00:00Z'
    if (Test-ApprovedRead $read @($rule)) { throw '过期授权被放行。' }
    $original = $ev.Xml
    $ev.Xml = $original.Replace('D:\fixture\sample.jsonl','D:\fixture-other\sample.jsonl')
    if (Convert-ReadEvent $ev $config) { throw '目录边界过滤失败。' }
    $ev.Xml = $original.Replace('D:\fixture\sample.jsonl','C:\fixture\copy.zip')
    if (-not (Convert-ReadEvent $ev $config)) { throw '监测副本过滤失败。' }
    $ev.Xml = $original.Replace('0x1<','0x2<')
    if (Convert-ReadEvent $ev $config) { throw '写入被误判为读取。' }
    Write-Output '通过六项分类自测。'
    return
}

if ($Mode -eq 'PolicyStatus') {
    $flags = Get-FileAuditFlags
    Write-Output ("文件系统审计策略：flags=0x{0:X}，成功访问审计={1}" -f $flags, (($flags -band 1) -ne 0))
    return
}

if ($Mode -eq 'Arm') {
    $principal = [Security.Principal.WindowsPrincipal]::new([Security.Principal.WindowsIdentity]::GetCurrent())
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw '初始化需要管理员 PowerShell。'
    }
    if (-not (Test-Path -LiteralPath $root -PathType Container)) { throw '找不到测试目录。' }
    if (Test-Path -LiteralPath $statePath) { throw '已有审计基线，请用 Scan 或 Watch 续查。' }
    if (-not (Test-FileAuditEnabled)) {
        if (-not $EnableFileSystemAudit) { throw '文件系统成功读取审计未启用。确认后可用 -EnableFileSystemAudit 启用。' }
        & auditpol.exe /set "/subcategory:$auditId" /success:enable
        if ($LASTEXITCODE -ne 0) { throw "Windows 拒绝修改文件系统审计策略（auditpol 退出码 $LASTEXITCODE）。请查看上方原始错误。" }
        $flags = Get-FileAuditFlags
        if (($flags -band 1) -eq 0) {
            throw ("auditpol 已成功返回，但重新读取的系统策略仍未启用成功访问审计（flags=0x{0:X}）。" -f $flags)
        }
    }
    $downloads = Join-Path $env:USERPROFILE 'Downloads'
    $knownNames = @('astra_batch_001_import.jsonl','carbon_batch_001_import.jsonl','batch_001_semantic_review.jsonl',
        'astra_batch_001_tasks.jsonl','carbon_batch_001_tasks.jsonl',
        'EM-WSP-v030-test-transfer\astra_batch.zip','EM-WSP-v030-test-transfer\carbon_batch.zip')
    $known = @($knownNames | ForEach-Object { Join-Path $downloads $_ } | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
    foreach ($file in $ExtraFile) {
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) { throw "额外监测文件不存在：$file" }
    }
    $extra = @($known + $ExtraFile | ForEach-Object { [IO.Path]::GetFullPath($_) } | Sort-Object -Unique)
    Add-ReadAuditRule $root $true
    foreach ($file in $extra) { Add-ReadAuditRule $file $false }
    foreach ($file in (Get-ChildItem -LiteralPath $root -Recurse -File)) {
        if ($file.Extension -in @('.json','.jsonl','.zip')) { Add-ReadAuditRule $file.FullName $false }
    }
    # 用合成文件而非真题验证系统确实生成读取事件。
    $probe = Join-Path $root "read-probe-$([guid]::NewGuid().ToString('N')).json"
    $before = (Get-WinEvent -LogName Security -MaxEvents 1).RecordId
    try {
        [IO.File]::WriteAllText($probe, '{}')
        Add-ReadAuditRule $probe $false
        [void][IO.File]::ReadAllBytes($probe)
        $observed = $false
        for ($attempt = 0; $attempt -lt 5 -and -not $observed; $attempt++) {
            Start-Sleep -Milliseconds 450
            $last = (Get-WinEvent -LogName Security -MaxEvents 1).RecordId
            foreach ($event in (Get-AuditEvents $before $last)) {
                $read = Convert-ReadEvent $event @{root=$root; extra_files=@($probe)}
                if ($read -and $read.file -eq $probe -and $read.pid -eq $PID) { $observed = $true; break }
            }
        }
        if (-not $observed) { throw '合成探针未触发 4663，审计尚未验证。' }
    } finally {
        if ((Split-Path -Parent $probe) -eq $root -and [IO.File]::Exists($probe)) { [IO.File]::Delete($probe) }
    }
    [void][IO.Directory]::CreateDirectory($stateRoot)
    Write-State @{root=$root; extra_files=$extra; last_record_id=[long]$before; probe_path=$probe}
    Write-Output '已验证本机读取审计。可运行 Scan 或 Watch。'
    return
}

if (-not (Test-Path -LiteralPath $statePath -PathType Leaf)) { throw '请先运行 -Mode Arm 建立审计基线。' }

if ($Mode -eq 'Allow') {
    if ($ReaderPid -le 0 -or [string]::IsNullOrWhiteSpace($Reason)) { throw '请填写 ReaderPid 和 Reason。' }
    $process = Get-Process -Id $ReaderPid
    if (-not $process.Path) { throw '无法核对进程的程序路径。' }
    $owner = Invoke-CimMethod -InputObject (Get-CimInstance Win32_Process -Filter "ProcessId = $ReaderPid") -MethodName GetOwnerSid
    if ($owner.ReturnValue -ne 0 -or -not $owner.Sid) { throw '无法核对进程的 Windows 账户。' }
    $now = [datetimeoffset]::UtcNow
    $rule = @{pid=$ReaderPid; account_sid=$owner.Sid; executable=$process.Path; from_utc=$now.ToString('o')
        until_utc=$now.AddMinutes($Minutes).ToString('o'); reason=$Reason}
    $guard = [IO.File]::Open($lockPath,'OpenOrCreate','ReadWrite','None')
    try { [IO.File]::AppendAllText($ledgerPath, ($rule | ConvertTo-Json -Compress) + [Environment]::NewLine, $utf8) }
    finally { $guard.Dispose() }
    Write-Output '已登记临时读取授权，从此刻生效。'
    return
}

function Invoke-Scan {
    $guard = [IO.File]::Open($lockPath,'OpenOrCreate','ReadWrite','None')
    try {
        if (-not (Test-FileAuditEnabled)) { throw '文件访问审计已停用，监测存在缺口。' }
        $state = Get-Content -Raw -LiteralPath $statePath | ConvertFrom-Json
        $cursor = [long]$state.last_record_id
        $latest = [long](Get-WinEvent -LogName Security -MaxEvents 1).RecordId
        $oldest = [long](Get-WinEvent -LogName Security -Oldest -MaxEvents 1).RecordId
        if ($latest -lt $cursor -or $oldest -gt $cursor + 1) { throw 'Security 日志存在缺口，无法连续核对。' }
        $rules = @()
        if (Test-Path -LiteralPath $ledgerPath) { $rules = @(Get-Content -LiteralPath $ledgerPath | ForEach-Object { ConvertFrom-Json $_ }) }
        $findings = foreach ($event in (Get-AuditEvents $cursor $latest)) {
            if ($event.Id -eq 1102) { throw 'Security 日志被清除，无法连续核对。' }
            $read = Convert-ReadEvent $event $state
            if ($read -and $read.file -ne $state.probe_path -and -not (Test-ApprovedRead $read $rules)) { $read }
        }
        if ([long](Get-WinEvent -LogName Security -Oldest -MaxEvents 1).RecordId -gt $cursor + 1) {
            throw '扫描期间 Security 日志发生滚动，无法连续核对。'
        }
        foreach ($finding in $findings) {
            $entry = $finding | ConvertTo-Json -Compress
            [IO.File]::AppendAllText($alertsPath, $entry + [Environment]::NewLine, $utf8)
            Write-Output $entry
        }
        $state.last_record_id = $latest
        Write-State $state
        if ($Mode -eq 'Scan') { Write-Output "截至记录 $latest，发现 $(@($findings).Count) 次未经登记的读取。" }
    } finally {
        $guard.Dispose()
    }
}

if ($Mode -eq 'Scan') { Invoke-Scan; return }
while ($true) { Invoke-Scan; Start-Sleep -Seconds $IntervalSeconds }
