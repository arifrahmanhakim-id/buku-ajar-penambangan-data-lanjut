#!/bin/bash
# Menjalankan program dan merekam keluarannya, tiga sekaligus.  bash jalankan.sh k01 k02 ...
cd "$(dirname "$0")"; PY="${PY:-../../../BUKU REFERENSI/.venv/Scripts/python.exe}"; export PY PYTHONUTF8=1 PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 PYTHONHASHSEED=0
satu() { n=${1%.py}; m=$(date +%s); "$PY" "$1" > "hasil_$n.txt" 2> "/tmp/$n.err" && echo "ok    $n $(( $(date +%s)-m )) dtk" || { echo "GAGAL $n"; tail -5 "/tmp/$n.err"; exit 1; }; }
export -f satu; for a in "$@"; do ls ${a}*.py; done | xargs -P 3 -I{} bash -c 'satu {}'
