param(
    [string]$User = "m58387as",
    [string]$HostName = "csf3.itservices.manchester.ac.uk",
    [string]$Distro = "Ubuntu-24.04",
    [string]$ControlPersist = "12h",
    [string]$TmuxSession = "csf3",
    [switch]$NoTmux
)

$target = "$User@$HostName"
$sock = "~/.ssh/csf3_ctl"
$sshCmd = "mkdir -p ~/.ssh && chmod 700 ~/.ssh && if ssh -S $sock -O check $target >/dev/null 2>&1; then exec ssh -t -S $sock $target; else rm -f $sock && exec ssh -t -M -S $sock -o ControlPersist=$ControlPersist -o ServerAliveInterval=60 -o ServerAliveCountMax=3 $target; fi"

if ($NoTmux) {
    wsl -d $Distro -- bash -lc $sshCmd
} else {
    wsl -d $Distro -- tmux new-session -A -s $TmuxSession "bash -lc '$sshCmd'"
}
