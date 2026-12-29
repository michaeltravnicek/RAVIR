#!/bin/bash
# Turns the computer off after the pre-encoder research, also when Claude has no tokens left to do it.
# Needs: no training, nobody at the computer for 30 min, and `done` + 5 quiet min, or 45 quiet min.
# Cancel: touch morph_preencoder/cancel, or use the computer.
#   shutdown.sh          wait and turn off
#   shutdown.sh --dry    print the conditions once, never turn off

folder=$(dirname "$(readlink -f "$0")")
root=$(readlink -f "$folder/..")
session=$HOME/.claude/projects/-home-michael-RAVIR/0fc7d017-4a51-4b90-8923-b88a978a64a5
log=$folder/shutdown.log

minutes_quiet() {  # since the last change of the conversation, its subagents or the results
    local last
    last=$(find "$session.jsonl" "$session" "$root/research" "$folder" -type f -not -path "$log" \
           -printf '%T@\n' 2>/dev/null | sort -n | tail -1 | cut -d. -f1)
    echo $((($(date +%s) - ${last:-$(date +%s)}) / 60))
}

minutes_away() {  # since the last key or mouse movement, 0 when it cannot be found out
    local idle
    idle=$(gdbus call --session --dest org.gnome.Mutter.IdleMonitor --object-path /org/gnome/Mutter/IdleMonitor/Core \
           --method org.gnome.Mutter.IdleMonitor.GetIdletime 2>/dev/null | grep -oE '[0-9]+,' | tr -d ,)
    echo $((${idle:-0} / 60000))
}

trainings() {  # python processes working in this project
    local count=0 pid
    for pid in $(pgrep -u "$USER" -x 'python|python3|python3.10'); do
        [[ $(readlink "/proc/$pid/cwd") == "$root"* && $(readlink "/proc/$pid/exe") == *python* ]] &&
            tr '\0' ' ' < "/proc/$pid/cmdline" | grep -qE '(train|deep|emphasis|objects|twice|repeat|jobs|check|interpret|figures|analyse|pictures|toy|ideas|tune|cv|finetune|gpu_queue|inference|ravir)[a-z_]*\.py' &&
            count=$((count + 1))
    done
    echo $count
}

ready() {
    local needed=45
    [ -f "$folder/done" ] && needed=5
    [ "$(trainings)" -eq 0 ] && [ "$(minutes_quiet)" -ge $needed ] &&
        [ "$(minutes_away)" -ge 30 ]
}

if [ "$1" = "--dry" ]; then
    echo "quiet $(minutes_quiet) min, away $(minutes_away) min, trainings $(trainings), done $([ -f "$folder/done" ] && echo yes || echo no)"
    ready && echo "would turn off" || echo "would wait"
    exit
fi

echo "$(date '+%F %T') waiting" >> "$log"
while sleep 60; do
    [ -f "$folder/cancel" ] && { echo "$(date '+%F %T') cancelled" >> "$log"; exit; }
    ready || continue
    echo "$(date '+%F %T') turning off in 5 minutes" >> "$log"
    notify-send -u critical "Počítač se za 5 minut vypne" "Výzkum skončil. Zrušíte to pohybem myši."
    sleep 300
    [ -f "$folder/cancel" ] && { echo "$(date '+%F %T') cancelled" >> "$log"; exit; }
    ready || { echo "$(date '+%F %T') somebody came back, waiting" >> "$log"; continue; }
    echo "$(date '+%F %T') turning off" >> "$log"
    sync
    systemctl poweroff
    exit
done
