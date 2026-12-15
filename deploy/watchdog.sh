#!/bin/bash
# Every 5 min (cron from push.sh): a Telegram message when the bots stop working, and one when they recover.
# Runs outside polyvpn.slice, so it still gets through when the VPN is down. Messages are stable text
# (no ages or counts), so a lasting problem is reported once, not every 5 minutes.
set -u
. "$HOME/.telegram.env"
STATE="$HOME/.polymarketv2_watchdog"

p=()
for u in $(systemctl list-units 'polymarket*' --all --no-legend --plain | awk '{print $1}'); do
  systemctl is-active -q "$u" || p+=("${u%.service} non è attivo")
done
h=$(sudo -n wg show wgvpn latest-handshakes 2>/dev/null | awk '{print $2}')
if [ -n "$h" ] && { [ "$h" = 0 ] || [ $(( $(date +%s) - h )) -gt 300 ]; }; then
  p+=("VPN giù: il server non risponde, i bot non ricevono dati (kill switch)")
fi
# the 5m bot logs this once per cycle when the oracle works
journalctl -u polymarket-5m --since -12min --no-pager -o cat | grep -q 'Strike = oracle TWAP' ||
  p+=("5m: nessuno strike dall'oracolo negli ultimi 12 minuti")
# [BookLag] is logged at most once a minute while the book is > 2 s behind the exchange
lagged=$(journalctl -u polymarket-5m --since -12min --no-pager -o cat | grep -c '\[BookLag\]')
[ "$lagged" -ge 8 ] && p+=("5m: book in ritardo sull'exchange da almeno 8 degli ultimi 12 minuti (non tradiamo)")

now=$(printf '%s\n' "${p[@]}")
now=${now:-ok}
[ "$now" = "$(cat "$STATE" 2>/dev/null || echo ok)" ] && exit 0
echo "$now" > "$STATE"
if [ "$now" = ok ]; then text="✅ polymarketv2: tutto di nuovo ok"; else text=$'🚨 polymarketv2\n'"$now"; fi
curl -s --max-time 20 -o /dev/null --data-urlencode "chat_id=$TELEGRAM_CHAT_ID" --data-urlencode "text=$text" \
  "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendMessage"
echo "$(date -u +%FT%TZ) sent: $now"
