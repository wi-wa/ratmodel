#!/bin/bash
# Birget. Run from / with a non-login shell. Bind only the local filesystems.
set -eu
umask 077
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
cd /
system=${RATMODEL_SYSTEM_ROOT:?Set RATMODEL_SYSTEM_ROOT to a local directory under /data}
case "$repo" in /data/*) ;; *) echo "Use a local /data checkout" >&2; exit 2 ;; esac
case "$system" in /data/*) ;; *) echo "Use a local /data system root" >&2; exit 2 ;; esac
exec /usr/bin/env -i HOME="${RATMODEL_LOCAL_HOME:-$system/home}" USER="${USER:-$(id -u)}" LOGNAME="${USER:-$(id -u)}" \
    RATMODEL_SYSTEM_ROOT="$system" RATMODEL_GPU_UUIDS="${RATMODEL_GPU_UUIDS-}" \
    RATMODEL_MODEL_ROOT="${RATMODEL_MODEL_ROOT:-$system/models}" \
    P="${RATMODEL_VENV:-$system/venvs/ratsynth-qwen4-vllm}/bin/python" \
    CC="${CC:-gcc-13}" CXX="${CXX:-g++-13}" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}" \
    SHELL=/bin/bash PATH=/usr/bin:/bin:/usr/sbin:/sbin LANG=C LC_ALL=C TZ=Europe/Oslo \
    TERM=xterm-256color PYTHONUTF8=1 PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /usr/bin/bwrap --unshare-user \
    --ro-bind /usr /usr --ro-bind /etc /etc --ro-bind /opt /opt \
    --symlink usr/lib /lib --symlink usr/lib64 /lib64 --symlink usr/bin /bin --symlink usr/sbin /sbin \
    --ro-bind /sys /sys --dev-bind /dev /dev --proc /proc --bind /tmp /tmp --bind /data /data \
    --dir /run --dir /var --symlink /tmp /var/tmp --chdir "$repo" \
    /bin/bash --noprofile --norc -c '
        set -e
        if /usr/bin/grep -Eq " - (nfs4?|cifs)| /Home( |/)" /proc/self/mountinfo; then
            echo "Unexpected network filesystem or automounter in the private namespace" >&2
            exit 1
        fi
        if [[ -z "$RATMODEL_GPU_UUIDS" ]]; then unset RATMODEL_GPU_UUIDS; fi
        export PYTHONPATH=$PWD/scripts
        socket=$RATMODEL_SYSTEM_ROOT/tmp/ratmodel-articles-local.sock
        mux=(/usr/bin/tmux -S "$socket" -f /dev/null)
        case "${1-}" in
            sessions) exec "${mux[@]}" list-sessions ;;
            qwen2x-fleet) cmd="v2_fleet.py --continue-run"; log=qwen4-2x-continue/fleet.log ;;
            qwen2x-continue) cmd=v2_continue.py; log=qwen4-2x-continue/client.log ;;
            qwen36-server-[23456]) gpu=${1##*-}; cmd="v2_36_server.py $gpu"; log="qwen4-v2-36/server-$gpu.log" ;;
            qwen36-server) cmd=v2_36_server.py; log=qwen4-v2-36/server.log ;;
            qwen36-write) cmd=v2_36.py; log=qwen4-v2-36/client.log ;;
            run) shift; exec "$@" ;;
            *) echo "Expected a specific article session, sessions, or run COMMAND" >&2; exit 2 ;;
        esac
        printf -v python_cmd "%q" "$P"
        exec "${mux[@]}" new-session -d -s "$1" -c "$PWD" "umask 077; exec $python_cmd -u scripts/$cmd >>outputs/$log 2>&1"
    ' local-articles "$@"
