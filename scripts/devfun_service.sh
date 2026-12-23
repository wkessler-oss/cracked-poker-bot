#!/bin/bash
# Run the DevFun Playground bot (free play only) as a macOS login service.
#
#   scripts/devfun_service.sh start    (re)start now and at every login; asks for the API key once
#   scripts/devfun_service.sh stop     stop, leave the arena's lobby, and do not start at login
#   scripts/devfun_service.sh status   is it running, and rank and chips this season
#
# It enters each new Playground season by itself.
set -euo pipefail
cd "$(dirname "$0")/.."
LABEL=com.pokerbot.devfun
KEY_ITEM=devfun-arena-api-key
KEY_VAR=DEVFUN_ARENA_API_KEY
KEY_NAME="DevFun Arena"
OUT=logs/devfun_service.log
HEARTBEAT=logs/devfun_heartbeat.json
SUPERVISE=(--log logs/devfun_playground.jsonl --heartbeat "$HEARTBEAT"
           --summary logs/devfun_daily_summary.jsonl --stall-minutes 30)
BOT=(.venv/bin/python -u scripts/devfun_bot.py --competition playground --allow-free-rebuy
     --search-seconds 4 --sleep-hook --agent-option pf_deep_cap --agent-option aggro_damp=0.8
     --agent-option pf_hyper_call=0.3 --agent-option hu_overbet_floor=0.25 --log logs/devfun_playground.jsonl)
. scripts/service_common.sh

case "${1:-}" in
run) service_run ;;
start) service_start devfun_service.sh ;;
stop)
    service_stop
    # Otherwise the arena keeps seating us and folds every hand by timeout.
    DEVFUN_ARENA_API_KEY="$(service_key)" .venv/bin/python scripts/devfun_leave.py
    ;;
status) service_status; .venv/bin/python scripts/devfun_status.py ;;
*) sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
