#!/bin/bash
# Ship the committed HEAD to the server and restart the paper bots.
#   bash deploy/push.sh
# Only committed code goes over (git archive); .env, logs and .venv on the server are kept.
set -euo pipefail
HOST=${HOST:-polyvm}   # ~/.ssh/config alias: public IP, key-only SSH (deploy/open_ssh.sh)
KEY=${KEY:-$HOME/.ssh/boston-paper-vm_key.pem}
DIR=/home/azureuser/polymarketv2
DAILY_MODELS=${DAILY_MODELS:-"fhs brownian"}

# autocrlf off: a Windows checkout would otherwise ship CRLF shell scripts and units
git -c core.autocrlf=false archive HEAD | ssh -i "$KEY" "$HOST" "mkdir -p $DIR && tar -xm -C $DIR"
ssh -i "$KEY" "$HOST" bash -s <<EOF
set -e
cd $DIR
[ -f .env ] || cp .env.example .env
~/.local/bin/uv sync --frozen -q
sudo cp deploy/polymarket-5m.service deploy/polymarket-daily@.service /etc/systemd/system/
sudo systemctl daemon-reload
# polymarket-5m needs the PolyBolt (CLOB) credentials in .env, see CLAUDE.md
sudo systemctl enable -q polymarket-5m
sudo systemctl restart polymarket-5m
for m in $DAILY_MODELS; do
  sudo systemctl enable -q polymarket-daily@\$m
  sudo systemctl restart polymarket-daily@\$m
done
# daily Telegram summary at 08:00 UTC, and Drive sync at 03:00 UTC once rclone is configured
# Drop every line of ours before re-adding them ('polymarketv2/' missed the report line, which piled up once per deploy)
( crontab -l 2>/dev/null | grep -v 'polymarketv2' ;
  echo "0 8 * * * cd $DIR && set -a && . \$HOME/.telegram.env && set +a && .venv/bin/python tools/report.py --send >> \$HOME/polymarketv2_report.log 2>&1" ;
  echo "0 3 * * * bash $DIR/deploy/sync_drive.sh >> \$HOME/polymarketv2_sync.log 2>&1" ;
  echo "*/5 * * * * bash $DIR/deploy/watchdog.sh >> \$HOME/polymarketv2_watchdog.log 2>&1" ) | crontab -
systemctl list-units 'polymarket*' --no-legend --plain
EOF
