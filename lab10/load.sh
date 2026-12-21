#!/bin/sh
set -eu
mkdir -p lab10/results
summary=$(mktemp)
trap 'rm -f "$summary"' EXIT
for n in 1 10 50 100; do
  log="lab10/logs/locust$n.txt"
  mkdir -p lab10/logs
  python -m locust -f lab10/locustfile.py --host=http://127.0.0.1:8810 \
    --headless -u "$n" -r 100 -t 18s --reset-stats --only-summary \
    --csv "lab10/results/users$n" >"$log" 2>&1 || { cat "$log"; exit 1; }
  grep 'Aggregated' "$log" >>"$summary"
done
test "$(wc -l <"$summary")" -eq 8
cp "$summary" lab10/results/locust_final.txt
cat "$summary"
