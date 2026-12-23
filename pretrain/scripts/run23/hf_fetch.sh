#!/bin/bash
#SBATCH --account=nn12233k
#SBATCH --partition=small
#SBATCH --job-name=hf-fetch
#SBATCH -c 16 --mem=16G -t 08:00:00
#SBATCH --output=/cluster/work/projects/nn12233k/wiwal2741/run23/logs/%x-%j.out
# Download the Hugging Face dataset Ambulare/ratmodel (public) into $OUT, 8 files at a time, and check every file's
# sha256 against the LFS ids in hf_files.tsv (path, size, sha256). Run again to fetch what is missing or wrong.
#   sbatch scripts/run23/hf_fetch.sh
OUT=/cluster/work/projects/nn12233k/wiwal2741/run23/hf
LIST=/cluster/projects/nn12233k/wiwal2741/pretrain/claude/scripts/run23/hf_files.tsv
mkdir -p $OUT
cd $OUT
fetch() {
  p=$1; size=$2; sum=$3
  if [ -f "$p" ] && [ "$(stat -c %s "$p")" = "$size" ] && [ -f "$p.ok" ]; then return 0; fi
  mkdir -p "$(dirname "$p")"
  curl -sSL --retry 5 --retry-delay 10 -o "$p.part" "https://huggingface.co/datasets/Ambulare/ratmodel/resolve/main/$p" || { echo "FAIL download $p"; return 1; }
  if [ "$sum" != "-" ]; then
    got=$(sha256sum "$p.part" | cut -d' ' -f1)
    [ "$got" = "$sum" ] || { echo "FAIL sha256 $p"; return 1; }
  fi
  mv "$p.part" "$p" && touch "$p.ok" && echo "ok $p"
}
export -f fetch
awk -F'\t' '{print $1" "$2" "($3==""?"-":$3)}' $LIST | xargs -P 8 -n 3 bash -c 'fetch "$0" "$1" "$2"'
echo "files ok: $(ls -1 $(awk -F'\t' '{print $1".ok"}' $LIST) 2>/dev/null | wc -l) of $(wc -l < $LIST)"
echo done
