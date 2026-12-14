#!/bin/sh
# Bots run in polyvpn.slice; their sockets are marked 0x5151, routed by `ip rule fwmark 0x5151 lookup 5151`
# into wgvpn (a VPN provider's WireGuard config), and dropped if they would leave any other way (kill switch for the bots only).
# The cgroup id is resolved when the rule loads, so every bot reloads this in ExecStartPre.
# Switch: with wg-quick@wgvpn disabled the rules are removed and the bots go out directly
# (`systemctl disable --now wg-quick@wgvpn`, restart the bots; enable --now + restart to go back).
if ! systemctl is-enabled -q wg-quick@wgvpn 2>/dev/null; then
  nft delete table inet polyvpn 2>/dev/null
  exit 0
fi
nft -f - <<'EOF'
table inet polyvpn
delete table inet polyvpn
table inet polyvpn {
  chain out {
    type route hook output priority mangle;
    meta mark 0x5152 return  # wgvpn's own UDP (FwMark), still owned by the bot socket: never re-enter the tunnel
    socket cgroupv2 level 1 "polyvpn.slice" meta mark set 0x5151
  }
  chain post {
    type filter hook postrouting priority 0;
    meta mark 0x5151 oifname != { "wgvpn", "tailscale0", "lo" } drop
  }
  chain nat {
    type nat hook postrouting priority srcnat;
    oifname "wgvpn" masquerade
  }
}
EOF
