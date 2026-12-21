#!/bin/sh
set -eu
for n in 1 10 50 100; do
  python -m locust -f lab10/locustfile.py --host=http://127.0.0.1:8810 --headless -u "$n" -r 100 -t 18s --reset-stats --only-summary --csv "lab10/results/users$n"
done
