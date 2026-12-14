#!/bin/bash
# Renew the bots' WireGuard key when the provider stops accepting the old one (no handshake).
# Run it yourself, interactively:  ssh -t polyvm bash polymarketv2/deploy/vpn_rekey.sh
# It asks for an access token from the VPN account page (NordVPN: Services > NordVPN > Manual setup),
# fetches the account's NordLynx private key with it, and writes it into /etc/wireguard/wgvpn.conf.
# The token is read without echo and never stored.
set -eu
C=/etc/wireguard/wgvpn.conf
read -rsp "Access token: " TOKEN; echo
KEY=$(curl -sf --max-time 20 -u "token:$TOKEN" https://api.nordvpn.com/v1/users/services/credentials |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["nordlynx_private_key"])')
unset TOKEN
[ -n "$KEY" ] || { echo "no key returned (token wrong or expired?)"; exit 1; }
sudo cp "$C" "$C.bak"
# the account key works without the session's preshared key
sudo sed -i -e "s#^PrivateKey = .*#PrivateKey = $KEY#" -e '/^PresharedKey/d' "$C"
unset KEY
sudo systemctl restart wg-quick@wgvpn
for i in $(seq 1 10); do
  h=$(sudo wg show wgvpn latest-handshakes | awk '{print $2}')
  if [ "$h" != 0 ]; then echo "VPN up: $(sudo systemd-run -q --slice=polyvpn.slice --pipe --wait curl -s --max-time 8 ifconfig.me)"; exit 0; fi
  sleep 2
done
echo "still no handshake; the old config is in $C.bak"
exit 1
