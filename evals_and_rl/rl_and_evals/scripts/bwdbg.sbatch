#!/bin/bash
#SBATCH --partition=accel
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:05:00
#SBATCH --job-name=bwdbg
# Submit with scripts/submit.sh: it gives sbatch the account and the log file and passes PROJECT and WORK to the job.
: "${PROJECT:?PROJECT is not set: submit with scripts/submit.sh (see README.md)}" "${WORK:?WORK is not set: submit with scripts/submit.sh (see README.md)}"
image=$PROJECT/pretrain/tools/containers/sglang-v0.5.10.post1-arm64.sif
echo "== host"; python3 --version; ls /usr/bin/python3* | tr '\n' ' '; echo; apptainer --version; which unshare tar gzip awk base64 2>&1 | tr '\n' ' '; echo
bwrap --unshare-all --ro-bind / / --proc /proc --dev /dev --tmpfs /tmp bash -c 'echo host bwrap ok $(id -u)' 2>&1
t='bwrap --unshare-all --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp bash -c "echo BWRAP-OK" 2>&1 | head -2'
B="--bind /usr/bin/bwrap:/usr/local/bin/bwrap"
for opt in "" "--userns" "-C" "--no-mount hostfs" "--writable-tmpfs" "--no-privs" "--unsquash" "--userns --unsquash" "--fakeroot" "--no-mount proc,sys,dev,devpts,tmp,home,cwd" "--underlay" "--no-init"; do
  echo "== apptainer exec $opt"; timeout 120 apptainer exec $opt $B "$image" bash -c "$t" 2>&1 | grep -v gocryptfs | head -3
done
echo "== inside (default): mountinfo, unshare test"
apptainer exec $B "$image" bash -c 'head -30 /proc/self/mountinfo | cut -c1-200; echo; unshare -Urm bash -c "mkdir -p /tmp/x && mount --rbind /usr /tmp/x && echo UNSHARE-RBIND-OK; mount --bind /usr /tmp/x && echo UNSHARE-BIND-OK; mount -t tmpfs t /tmp/x && echo TMPFS-OK" 2>&1; unshare -Urmpf --mount-proc bash -c "echo pidns ok; ls /proc | grep -c ^[0-9]" 2>&1; unshare -Urn bash -c "echo netns ok; ls /sys/class/net" 2>&1' 2>&1 | grep -v gocryptfs
