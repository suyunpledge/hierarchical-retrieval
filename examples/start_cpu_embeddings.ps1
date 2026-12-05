# Run one shared CPU embedding server in the foreground. Ctrl+C stops it.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$ModelPath,
    [string]$LlamaServer = 'llama-server',
    [ValidateRange(1, 65535)][int]$Port = 8101,
    [ValidateRange(1, 86400)][int]$IdleSeconds = 30
)
$ErrorActionPreference = 'Stop'
$modelFile = Get-Item -LiteralPath $ModelPath
if ($modelFile.PSIsContainer) { throw 'ModelPath must be a GGUF file.' }
& $LlamaServer -m $modelFile.FullName --embedding --pooling cls --host 127.0.0.1 --port $Port `
    -c 8192 -ub 8192 --parallel 1 --threads 4 --threads-batch 4 --device none --gpu-layers 0 `
    --no-op-offload --no-kv-offload --sleep-idle-seconds $IdleSeconds --no-webui
exit $LASTEXITCODE
