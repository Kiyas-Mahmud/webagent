#!/bin/bash
# Stops the web-v2 comparison safely at 16:45 (SIGINT -> runner closes workers; episodes resume next day).
LOG=/home/aiub/kiyas/webagent/.task2-assets/comparison/web-v2-autostop.log
s=$(( $(date -d '16:45' +%s) - $(date +%s) ))
[ "$s" -le 0 ] && { echo "not armed $(date): 16:45 already passed" >> $LOG; exit 0; }
echo "armed $(date), stopping in ${s}s" >> $LOG
sleep $s
pkill -INT -f "[c]ompare_agents.py run|[r]un_agent.py"; echo "SIGINT sent $(date)" >> $LOG
for i in $(seq 1 60); do pgrep -f "[c]ompare_agents.py run|[r]un_agent.py|[m]odel_worker|[w]eb_worker" >/dev/null || break; sleep 5; done
pkill -TERM -f "[m]odel_worker|[w]eb_worker" 2>/dev/null
sleep 5
pgrep -af "[c]ompare_agents.py run|[m]odel_worker|[w]eb_worker" >> $LOG || echo "all stopped $(date)" >> $LOG
