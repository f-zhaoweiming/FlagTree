#!/bin/bash
set -eu
sdk=/tmp/cam-interface.f61RD7xm
root=$sdk/rootfs
[[ -s $sdk/image-libpath && -x $root/usr/bin/python3.12 ]] || { echo 'Private runtime is incomplete' >&2; exit 2; }
card=$1
shift
[[ $card =~ ^[0-7]$ ]] || exit 2
mounts=()
for dev in /dev/cambricon_ctl /dev/cambricon_gdr "/dev/cambricon_dev$card" "/dev/cambricon_ipcm$card"; do
    [[ ! -c $dev ]] || mounts+=(--dev-bind "$dev" "$dev")
done
libs=$(cat "$sdk/image-libpath")
ext=()
if [[ -d $sdk/extra ]]; then
    ext=(--ro-bind "$sdk/extra" /opt/extra)
    libs="/opt/extra:$libs"
fi
exec env -i PATH=/usr/bin:/bin LC_ALL=C bwrap --die-with-parent --unshare-user --unshare-pid --unshare-net --unshare-ipc --unshare-uts \
    --hostname "$(hostname)" --ro-bind "$root" / --proc /proc --dev /dev --ro-bind /sys /sys \
    --tmpfs /tmp --tmpfs /run "${mounts[@]}" "${ext[@]}" \
    --setenv PATH /usr/bin:/bin --setenv LC_ALL C --setenv HOME /tmp \
    --setenv LD_LIBRARY_PATH "$libs" --setenv PYTHONDONTWRITEBYTECODE 1 \
    /usr/bin/python3.12 -B "$@"
