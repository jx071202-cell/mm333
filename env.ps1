$base = $PSScriptRoot
if ($base -ne 'D:\StormEye_V2') { throw 'This local rig requires D:\StormEye_V2' }
Set-Location -LiteralPath $base
$cache = Join-Path $base 'work\temp'
foreach ($key in 'TEMP','TMP','TMPDIR','HOUDINI_TEMP_DIR','HOUDINI_USER_PREF_DIR','HOUDINI_DSO_ERROR_LOG_DIR','BLENDER_USER_RESOURCES','BLENDER_USER_CONFIG','BLENDER_USER_SCRIPTS','BLENDER_USER_DATAFILES','CUDA_CACHE_PATH','OPTIX_CACHE_PATH','XDG_CACHE_HOME','PYTHONPYCACHEPREFIX','APPDATA','LOCALAPPDATA') {
    $path = Join-Path $cache $key
    [void][IO.Directory]::CreateDirectory($path)
    Set-Item "Env:$key" $path
}
$env:PYTHONDONTWRITEBYTECODE='1'
$env:HOUDINI_NO_SPLASH='1'
$hy='D:\SideFX\Houdini22.0.508\bin\hython.exe'
$bl='C:\Program Files\Blender Foundation\Blender 5.3\blender.exe'
$py='C:\Program Files\Blender Foundation\Blender 5.3\5.3\python\bin\python.exe'
$env:HOUDINI_USER_PREF_DIR = Join-Path $cache "houdini__HVER__"
# Houdini's USD DLL scan cannot open user application folders in this sandbox.
$env:Path = (($env:Path -split ';') | Where-Object { $_ -notmatch '^C:\\Users\\[^\\]+\\AppData\\' }) -join ';'
$env:BLENDER_TEMP = $env:TEMP
$env:HOUDINI_OCL_CACHE_DIR = $env:HOUDINI_TEMP_DIR
$env:NUMBA_CACHE_DIR = $env:TMPDIR
$env:PYTHONNOUSERSITE = '1'
