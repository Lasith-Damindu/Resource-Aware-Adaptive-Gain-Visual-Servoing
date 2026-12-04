# Start the container on Windows (Docker Desktop); desktop at http://localhost:6080
$ErrorActionPreference = "Stop"
$Image = if ($env:IMAGE) { $env:IMAGE } else { "ra_avs:jazzy" }
$Name  = if ($env:NAME)  { $env:NAME }  else { "ra_avs" }
$Port  = if ($env:PORT)  { $env:PORT }  else { "6080" }
docker run -it --rm --ipc host -p "${Port}:80" -e DISPLAY=:1 `
    -v "${PSScriptRoot}:/root/RA-AVS" --name $Name $Image @args
