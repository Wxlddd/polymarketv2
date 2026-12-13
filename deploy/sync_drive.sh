#!/bin/bash
# Nightly: copy every log day to Google Drive, then delete days older than KEEP_DAYS from the
# server (the 5m bot writes ~600 MB/day and the VM has a few GB free). A day is deleted only
# after rclone has verified the copy (`rclone check`), so a failed upload never loses data.
# Needs an rclone remote named `gdrive` (rclone config). Without it, does nothing.
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"   # rclone lives there; cron's PATH does not include it
# Lowest CPU/IO priority, one file at a time, 4 MB/s cap and a small buffer: the bots must not notice.
LIGHT=(nice -n 19 ionice -c 3)
RC=(--transfers 1 --checkers 2 --bwlimit 4M --buffer-size 4M --use-mmap)
DIR=/home/azureuser/polymarketv2/logs
DEST=gdrive:polymarketv2/logs
KEEP_DAYS=${KEEP_DAYS:-2}
command -v rclone >/dev/null && rclone listremotes | grep -q '^gdrive:$' || { echo "$(date -u) rclone/gdrive not configured"; exit 0; }

"${LIGHT[@]}" rclone copy "$DIR" "$DEST" --exclude '*.log*' "${RC[@]}" -q || exit 1
cutoff=$(date -u -d "-$KEEP_DAYS days" +%F)
for d in "$DIR"/20??-??-??; do
  day=$(basename "$d")
  [[ "$day" < "$cutoff" ]] || continue
  if "${LIGHT[@]}" rclone check "$d" "$DEST/$day" --one-way "${RC[@]}" -q; then
    rm -rf "$d" && echo "$(date -u) archived $day"
  else
    echo "$(date -u) $day NOT deleted: check failed"
  fi
done
