# Sourced by the shell scripts: the RATMODEL_* values (README, "Local values") from the environment or from
# scripts/local.env next to this file (git-ignored), and `need NAME...` to stop with a clear message when one is missing.
_ratmodel_env="$(dirname "${BASH_SOURCE[0]}")/local.env"
if [ -f "$_ratmodel_env" ]; then
    while IFS='=' read -r _k _v; do
        if [[ $_k =~ ^RATMODEL_[A-Z_]+$ ]] && [ -z "${!_k:-}" ]; then export "$_k=$_v"; fi
    done < "$_ratmodel_env"
fi
need() {
    local k
    for k in "$@"; do
        if [ -z "${!k:-}" ]; then
            echo "$(basename "$0"): $k is not set: put $k=<value> in $_ratmodel_env or the environment (README, \"Local values\")" >&2
            exit 1
        fi
    done
}
