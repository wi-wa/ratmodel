#!/bin/bash
echo "== where: $(uname -m) $(uname -r)"; cat /etc/os-release | head -2
for b in bwrap unshare python3 bash busybox timeout prlimit setpriv nsenter; do printf "%s: %s\n" $b "$(command -v $b)"; done
bwrap --version 2>&1
cat /proc/sys/user/max_user_namespaces
echo "-- unshare test"; unshare -U -r -m -p -n -i -u -f --mount-proc bash -c 'id -u; ls /proc | head -3; ip a 2>&1 | head -2; echo ok' 2>&1 | tail -5
echo "-- bwrap test"; bwrap --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 --proc /proc --dev /dev --tmpfs /tmp --tmpfs /home/user --unshare-all --die-with-parent --chdir /home/user bash -c 'id; pwd; ls /; echo hi > f; cat f; python3 -c "print(1+1)"' 2>&1 | tail -8
ulimit -u; nproc; ps -u $USER --no-headers | wc -l; df -h /dev/shm /tmp | tail -2
