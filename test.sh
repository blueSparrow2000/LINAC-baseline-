#!/usr/bin/env bash
# Usage: bash test.sh [dataset_dir] [repeats] [all|random|worst]
# Compare final GPU RREFs with separate answer files; do not run CPU elimination.
set -euo pipefail
export LC_ALL=C
export CUDA_MODULE_LOADING=EAGER

usage() {
    echo "Usage: bash test.sh [dataset_dir=datasets_new] [repeats=5] [all|random|worst]"
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi
if (( $# > 3 )); then usage >&2; exit 2; fi

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
dataset_dir="${1:-$script_dir/datasets_new}"
repeats="${2:-5}"
kind="${3:-all}"

if [[ ! "$repeats" =~ ^[0-9]{1,5}$ ]]; then
    echo "Repeats must be an integer in 1..10000." >&2
    exit 2
fi
repeats=$((10#$repeats))
if (( repeats < 1 || repeats > 10000 )); then
    echo "Repeats must be an integer in 1..10000." >&2
    exit 2
fi
case "$kind" in
    all|random|worst) ;;
    *) echo "Kind must be all, random, or worst." >&2; exit 2 ;;
esac
if [[ ! -d "$dataset_dir" ]]; then
    echo "Dataset directory does not exist: $dataset_dir" >&2
    exit 2
fi

# Resolve a supplied relative path from the caller's working directory
dataset_dir=$(cd -- "$dataset_dir" && pwd)
input_dir="$dataset_dir/inputs"
answer_dir="$dataset_dir/answers"
result_dir="$dataset_dir/results"
scan_dir="$input_dir"
if [[ "$kind" != all ]]; then scan_dir="$input_dir/$kind"; fi
if [[ ! -d "$scan_dir" || ! -d "$answer_dir" ]]; then
    echo "Required input/answer directories are missing under $dataset_dir." >&2
    exit 2
fi

shopt -s globstar nullglob
cases=("$scan_dir"/**/*.txt)
if (( ${#cases[@]} == 0 )); then
    echo "No .txt matrix files found under $scan_dir." >&2
    exit 2
fi

# Use the original Makefile, without its CPU-test or generator targets
make -C "$script_dir" all
binary="$script_dir/linac_gf2"
if [[ ! -x "$binary" ]]; then
    echo "GPU executable not found after build: $binary" >&2
    exit 2
fi

mkdir -p -- "$result_dir"
summary="$result_dir/summary.tsv"
printf 'case\tstatus\trows\tcols\trank\trepeats\tmedian_ms\tmean_ms\tmin_ms\toutput\tlog\n' > "$summary"
passed=0
failed=0

for input in "${cases[@]}"; do
    relative="${input#"$input_dir/"}"
    expected="$answer_dir/$relative"
    output="$result_dir/$relative"
    log="${output%.txt}.log"
    mkdir -p -- "$(dirname -- "$output")"
    rm -f -- "$output"
    status=FAIL
    metrics=$'-\t-\t-\t-\t-\t-\t-'
    echo "Running $relative"

    if [[ ! -f "$expected" ]]; then
        printf 'Missing answer file: %s\n' "$expected" > "$log"
    elif "$binary" -i "$input" -o "$output" -e "$expected"  --mode rref --repeat "$repeats" > "$log" 2>&1; then
        # The original -e option compares every matrix entry with the answer
        # --check and --self-test are deliberately not passed here
        if grep -Fxq 'Expected matrix: PASS' "$log" &&
           grep -Fxq 'Solution is correct' "$log" && [[ -f "$output" ]]; then
            metrics=$(awk -F '\t' '$1 == "RESULT_TSV" && NF == 8 { print $2 "\t" $3 "\t" $4 "\t" $5 "\t" $6 "\t" $7 "\t" $8; exit }' "$log")
            if [[ -n "$metrics" ]]; then
                status=PASS
            else
                printf '\nMissing RESULT_TSV record; replace main.c with the supplied version.\n' >> "$log"
            fi
        else
            printf '\nMissing answer-comparison marker or output file.\n' >> "$log"
        fi
    fi

    if [[ "$status" == PASS ]]; then
        passed=$((passed + 1))
        printf 'PASS %s\n' "$relative"
    else
        failed=$((failed + 1))
        metrics=$'-\t-\t-\t-\t-\t-\t-'
        rm -f -- "$output"
        printf 'FAIL %s (see %s)\n' "$relative" "$log" >&2
        tail -n 5 -- "$log" >&2
    fi
    printf '%s\t%s\t%s\t%s\t%s\n'  "$relative" "$status" "$metrics" "$output" "$log" >> "$summary"
done

printf '\nCases=%d PASS=%d FAIL=%d\nSummary: %s\n'  "${#cases[@]}" "$passed" "$failed" "$summary"
if (( failed > 0 )); then exit 1; fi
