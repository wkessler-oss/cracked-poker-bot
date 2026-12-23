# Sourced by the *_service.sh scripts: run a bot as a macOS login service.
#
# They set LABEL, KEY_ITEM (login keychain), KEY_VAR (what the bot reads), KEY_NAME, OUT, HEARTBEAT,
# SUPERVISE (supervise.py options) and BOT (the command).
# launchd runs "<script> run" and restarts it if it dies; supervise.py restarts the bot.
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
JOB="gui/$(id -u)/$LABEL"

service_unload() {
    launchctl bootout "$JOB" 2>/dev/null || true
    for _ in $(seq 60); do launchctl print "$JOB" >/dev/null 2>&1 || return 0; sleep 1; done
    echo "the service did not stop" >&2; return 1
}

service_key() { security find-generic-password -s "$KEY_ITEM" -w; }

service_run() {
    local key; key="$(service_key)"
    export "$KEY_VAR=$key"
    pkill -f -- "${BOT[*]:1}" || true  # a bot orphaned by a killed supervisor: never play twice on one key
    caffeinate -i -w $$ &  # no idle sleep while this runs
    exec .venv/bin/python -u scripts/supervise.py "${SUPERVISE[@]}" -- "${BOT[@]}"
}

service_start() {  # $1: the calling script's name
    security find-generic-password -s "$KEY_ITEM" >/dev/null 2>&1 || {
        echo "Paste your $KEY_NAME API key (it is not shown; it goes to your login keychain):"
        security add-generic-password -a "$USER" -s "$KEY_ITEM" -w
    }
    service_unload
    mkdir -p logs "$(dirname "$PLIST")"
    cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
    <key>Label</key><string>$LABEL</string>
    <key>ProgramArguments</key><array><string>$PWD/scripts/$1</string><string>run</string></array>
    <key>RunAtLoad</key><true/>
    <key>KeepAlive</key><true/>
    <key>ThrottleInterval</key><integer>30</integer>
    <key>ExitTimeOut</key><integer>40</integer>
    <key>ProcessType</key><string>Interactive</string>
    <key>StandardOutPath</key><string>$PWD/$OUT</string>
    <key>StandardErrorPath</key><string>$PWD/$OUT</string>
</dict></plist>
EOF
    launchctl bootstrap "gui/$(id -u)" "$PLIST"
    echo "started; output in $OUT"
}

service_stop() { service_unload; rm -f "$PLIST"; echo "stopped"; }

service_status() {
    launchctl print "$JOB" 2>/dev/null | grep -E '^	(state|pid|runs|last exit code)' || echo "not running"
    cat "$HEARTBEAT"; echo
}
