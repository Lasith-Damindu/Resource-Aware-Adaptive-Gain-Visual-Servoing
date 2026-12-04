# Shell (or command) inside the running container (Windows).
$Name = if ($env:NAME) { $env:NAME } else { "ra_avs" }
if ($args.Count -eq 0) { docker exec -it $Name bash } else { docker exec -it $Name @args }
