# Dashboards through an SSH tunnel, so the PC and the browser can stay on a VPN.
# Needs a `polyvm-dash` host in ~/.ssh/config (HostName, User, IdentityFile and the two
# LocalForward lines 18080 -> <vm tailscale ip>:8080, 18081 -> :8081; see README).
# Open http://localhost:18080 (5m) and http://localhost:18081 (daily). Ctrl+C to close.
Start-Process "http://localhost:18080"
& "C:\Program Files\Git\usr\bin\ssh.exe" -N polyvm-dash
