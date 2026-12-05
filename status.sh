#!/usr/bin/env bash
# Progress of every experiment in this repo. Safe to run any time; read-only.
cd "$(dirname "$0")"
printf '\n=== running processes ===\n'
# Bracket the first char of each alternative so this pattern cannot match the
# shell that is running this script (pgrep -f sees its whole command line).
if ! pgrep -af "[b]uild/demos/|explore_[j]oin|pure_[j]oin|run_[v]b\.sh|run_[q]uery_join\.sh|run_[s]elf_join\.sh" ; then
  echo "  (nothing running)"
fi
printf '\n=== load / memory ===\n'
uptime | sed 's/^/  /'
free -g | awk 'NR<=2{print "  "$0}'

printf '\n=== logs, newest first (rows = PLOT lines, Done = finished cleanly) ===\n'
printf '  %-46s %6s %5s %7s  %s\n' LOG ROWS DONE AGE SIZE
find plots -name '*.log' -newermt '-14 days' -printf '%T@ %p\n' 2>/dev/null \
 | sort -rn | head -40 | while read -r ts f; do
    rows=$(grep -c '^PLOT,' "$f" 2>/dev/null)
    done_=$(grep -qE '^\[.*Done' "$f" && echo yes || echo NO)
    age=$(( ($(date +%s) - ${ts%.*}) / 60 ))
    printf '  %-46s %6s %5s %5dm  %s\n' "${f#plots/}" "$rows" "$done_" "$age" \
           "$(du -h "$f" | cut -f1)"
 done

printf '\n=== merged result sets ===\n'
for d in plots/*/; do
  [ -f "$d/all_plots.csv" ] || continue
  printf '  %-26s %6s PLOT rows   %s methods\n' "$(basename "$d")" \
     "$(wc -l < "$d/all_plots.csv")" \
     "$(cut -d, -f3 "$d/all_plots.csv" | sort -u | wc -l)"
done
echo
