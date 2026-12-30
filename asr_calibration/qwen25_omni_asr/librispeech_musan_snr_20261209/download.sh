#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/data"
file=test-clean.tar.gz
archive_dir=https://openslr.trmal.net/resources/12
checksum=$(curl -fsSL --retry 2 --connect-timeout 8 --max-time 30 "$archive_dir/md5sum.txt" | awk '$2=="test-clean.tar.gz" {print $1}')
[[ "$checksum" =~ ^[0-9a-f]{32}$ ]]
if [[ ! -s "$file" ]] || ! printf '%s  %s\n' "$checksum" "$file" | md5sum -c -; then
    curl -fL --connect-timeout 7 --max-time 35 --speed-time 15 --speed-limit 32768 \
        -C - https://openslr.magicdatatech.com/resources/12/"$file" -o "$file.part" ||
        curl -fL --retry 5 --retry-delay 2 --connect-timeout 12 --max-time 300 --speed-time 30 --speed-limit 32768 \
            -C - "$archive_dir/$file" -o "$file.part"
    printf '%s  %s\n' "$checksum" "$file.part" | md5sum -c -
    mv "$file.part" "$file"
fi
stat -c 'ARCHIVE_READY %s bytes %n' "$file"

