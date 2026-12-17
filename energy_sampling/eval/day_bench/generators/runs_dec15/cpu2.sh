#!/bin/bash
# second CPU process: waits for the all-group rebuild to finish (its last line, at most 4 h), then Clari-H on 3 molecules
source "$(dirname "$0")/env.sh"
OUT=C:/Users/mikem/AppData/Local/Temp/claude/2a693c8d9c6b4b73/24e25806-8015-453e-b0cc-543bc827df90/tasks/b7x7lg3o0.output
t=0; while ! grep -q "sanity exit" $OUT 2>/dev/null && [ $t -lt 14400 ]; do sleep 60; t=$((t + 60)); done
stamp "all-group rebuild finished or 4 h passed; starting Clari-H"
bash "$(dirname "$0")/clari.sh" clari-h dunven xdhurc fowbau
