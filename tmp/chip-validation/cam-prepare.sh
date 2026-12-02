set -eu
umask 077
sdk=$(mktemp -d /tmp/cam-interface.XXXXXXXX)
echo "$sdk"
cd /srv/yangle/hanwuji
for component in cntoolkit_v4.7.6 cnnl_v2.2.18; do
    deb=$(find "$component" -type f -name '*.deb' -print -quit)
    dpkg-deb --fsys-tarfile "$deb" | tar -x -C "$sdk" --wildcards --no-anchored 'libcnrt.so*' 'libcnnl*.so*' 'libcndrv.so*' 'libcn_api*.so*' 'libcnbin*.so*' 'libcndrv*.so*' 'libcnpapi.so*' 'libcnnl_plugin*.so*' 2>"$sdk/extract-$component.log" || :
done
find "$sdk" -name '*.so*' -printf '%f\n' | sort -u | head -65
libdirs=$(find "$sdk" -name '*.so*' -printf '%h\n' | sort -u | paste -sd :)
printf '%s\n' "$libdirs" > "$sdk/libpath"
for lib in libcnrt.so libcnnl.so; do
    f=$(find "$sdk" -name "$lib" -print -quit)
    if test -n "$f"; then LD_LIBRARY_PATH="$libdirs" ldd "$f" 2>&1 | grep -E 'not found|GLIBC' | head -18 || :; fi
done
command -v bwrap runc crun proot unshare || true
