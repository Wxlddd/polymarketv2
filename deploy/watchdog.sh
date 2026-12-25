#!/bin/bash
# Every 5 min (cron from push.sh): a Telegram message when the bots stop working, and one when they recover.
# Runs outside polyvpn.slice, so it still gets through when the VPN is down. Messages are stable text
# (no ages or counts), so a lasting problem is reported once, then again every REMIND_H hours.
set -u
. "$HOME/.telegram.env"
STATE="$HOME/.polymarketv2_watchdog"
REMIND_H=${REMIND_H:-6}

p=()
for u in $(systemctl list-units 'polymarket*' --all --no-legend --plain | awk '{print $1}'); do
  systemctl is-active -q "$u" || p+=("${u%.service} non è attivo")
done
h=$(sudo -n wg show wgvpn latest-handshakes 2>/dev/null | awk '{print $2}')
if [ -n "$h" ] && { [ "$h" = 0 ] || [ $(( $(date +%s) - h )) -gt 300 ]; }; then
  p+=("VPN giù: il server non risponde, i bot non ricevono dati (kill switch)")
fi
# the 5m bot logs this once per cycle when it can price it. 20 min: without the Chainlink feed the strike
# is Polymarket's published one, which comes 10-280 s into the cycle and in ~3% of cycles not at all
journalctl -u polymarket-5m --since -20min --no-pager -o cat | grep -qE 'Strike = (oracle TWAP|published)' ||
  p+=("5m: nessuno strike utilizzabile negli ultimi 20 minuti, il bot non fa trade")
# [BookLag] is logged at most once a minute while the book is > 2 s behind the exchange
lagged=$(journalctl -u polymarket-5m --since -12min --no-pager -o cat | grep -c '\[BookLag\]')
[ "$lagged" -ge 8 ] && p+=("5m: book in ritardo sull'exchange da almeno 8 degli ultimi 12 minuti (non tradiamo)")

now=$(printf '%s\n' "${p[@]}")
now=${now:-ok}
if [ "$now" = "$(cat "$STATE" 2>/dev/null || echo ok)" ]; then
  { [ "$now" = ok ] || [ -z "$(find "$STATE" -mmin +$((REMIND_H * 60)))" ]; } && exit 0
fi
echo "$now" > "$STATE"
if [ "$now" = ok ]; then text="✅ polymarketv2: tutto di nuovo ok"; else text=$'🚨 polymarketv2\n'"$now"; fi
curl -s --max-time 20 -o /dev/null --data-urlencode "chat_id=$TELEGRAM_CHAT_ID" --data-urlencode "text=$text" \
  "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/sendMessage"
echo "$(date -u +%FT%TZ) sent: $now"
