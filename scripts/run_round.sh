#!/usr/bin/env bash
# Боевой прогон статей через KIE: статьи параллельно (не больше MAXJ процессов), у каждой своя БД и отчёт.
#
#   scripts/run_round.sh <имя_прогона> solar:D021 rag:D002 ...
#
# Результат: data/runs/<имя_прогона>/<domain>_<PID>.{sqlite,jsonl,log} и run_info.txt (время, коммит, режим).
# Режим по умолчанию — «C» из финала (docs/verification/summary_2026-11-22.md): части этапа параллельно
# (VINITI_PART_WORKERS=4), без рассуждений на простых этапах (KIE_NO_THINK_STAGES), добор (VINITI_RECALL=1),
# терпимый режим и чтение графиков. Любую переменную можно переопределить в окружении, например:
#   MAXJ=2 VINITI_PART_WORKERS=1 KIE_NO_THINK_STAGES= scripts/run_round.sh check solar:D005
# SET=test — набор test вместо dev; REVIEWS=путь.json — ручные решения об отборе (cli --reviews).
set -u
ROUND="${1:?имя прогона}"; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SET="${SET:-dev}"
MAXJ="${MAXJ:-4}"
PY="${VINITI_PYTHON:-python}"
OUT="$ROOT/data/runs/$ROUND"
mkdir -p "$OUT"
cd "$ROOT" || exit 1

export PYTHONUTF8=1 HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export LLM_TIMEOUT="${LLM_TIMEOUT:-300}" VINITI_TOLERANT="${VINITI_TOLERANT:-1}" VINITI_CHARTS="${VINITI_CHARTS:-on}"
export VINITI_RECALL="${VINITI_RECALL:-1}" VINITI_PART_WORKERS="${VINITI_PART_WORKERS:-4}" VINITI_PRESUME_SCOPE="${VINITI_PRESUME_SCOPE:-1}"
export KIE_NO_THINK_STAGES="${KIE_NO_THINK_STAGES-publication_materials,publication_datasets_tasks,configurations}"
REVIEW_ARGS=()
[ -n "${REVIEWS:-}" ] && REVIEW_ARGS=(--reviews "$REVIEWS")

echo "start $(date +%H:%M:%S) commit $(git rev-parse --short HEAD 2>/dev/null) set $SET maxj $MAXJ" \
     "workers $VINITI_PART_WORKERS nothink ${KIE_NO_THINK_STAGES:-none} recall $VINITI_RECALL items $*" | tee -a "$OUT/run_info.txt"
for item in "$@"; do
  while [ "$(jobs -rp | wc -l)" -ge "$MAXJ" ]; do wait -n; done
  domain=${item%%:*}; pid=${item##*:}; name="${domain}_${pid}"
  (
    "$PY" -X utf8 cli.py run "$domain" "data/packs/$domain/$SET" --provider kie --pdf "$pid" "${REVIEW_ARGS[@]}" \
        --db "$OUT/$name.sqlite" --report "$OUT/$name.jsonl" --cache-dir data/cache/llm/full5 > "$OUT/$name.log" 2>&1
    echo "$domain $pid exit $? $(date +%H:%M:%S)" | tee -a "$OUT/run_info.txt"
  ) &
done
wait
echo "all done $(date +%H:%M:%S)" | tee -a "$OUT/run_info.txt"
