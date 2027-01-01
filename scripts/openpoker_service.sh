#!/bin/bash
# Run the live Open Poker bot as a macOS login service, independent of any terminal.
#
#   scripts/openpoker_service.sh start    (re)start now and at every login; asks for the API key once
#   scripts/openpoker_service.sh stop     stop, and do not start at login
#   scripts/openpoker_service.sh status   is it running, and the last heartbeat
#
# The API key lives in the login keychain.  A closed lid still sleeps the Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL=com.pokerbot.openpoker
KEY_ITEM=openpoker-api-key
KEY_VAR=OPENPOKER_API_KEY
KEY_NAME="Open Poker"
OUT=logs/op_service.log
HEARTBEAT=logs/heartbeat.json
SUPERVISE=(--log logs/op_live.jsonl)
BOT=(.venv/bin/python -u scripts/openpoker_bot.py --hands 100000000 --search-seconds 4
     --pf-shove-top 0.05 --pf-jam-top 0.1 --pf-push-top 0.1 --leave-at 4000 --log logs/op_live.jsonl --opponents-db logs/opponents.db)
. scripts/service_common.sh

case "${1:-}" in
run) service_run ;;
start) service_start openpoker_service.sh ;;
stop) service_stop ;;
status) service_status ;;
*) sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
