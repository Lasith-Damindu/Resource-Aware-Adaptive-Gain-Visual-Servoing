# Build the image (Windows). Extra args go to docker build.
$ErrorActionPreference = "Stop"
$Image = if ($env:IMAGE) { $env:IMAGE } else { "ra_avs:jazzy" }
Push-Location $PSScriptRoot
try { docker build --rm -t $Image -f Dockerfile @args . } finally { Pop-Location }
