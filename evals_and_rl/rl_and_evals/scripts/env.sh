# Sourced by the shell scripts here: reads the private values of this machine and user from .env.local beside rl/ and
# scripts/ (git-ignored) when that file exists; values already in the environment are kept if the file is absent.
#   need VAR ...   stops with a message naming the first variable that is not set
_rl_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [ -f "$_rl_root/.env.local" ]; then set -a; . "$_rl_root/.env.local"; set +a; fi
need() {
    local v
    for v in "$@"; do
        [ -n "${!v:-}" ] || { echo "$v is not set: export it, or put $v=... in $_rl_root/.env.local (see README.md)" >&2; exit 1; }
    done
}
