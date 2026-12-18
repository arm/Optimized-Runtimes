#!/bin/bash
# Print the expected files and hashes for one build job. The draft release
# recomputes the same manifest from the retained files before attaching them.
set -euo pipefail

version=$(cat VERSION)
case $1 in
    build)
        deb_version=$(dpkg-parsechangelog -l debian/model/changelog -SVersion)
        packages=("arm-yolo26n-model_${deb_version}_all.deb")
        runtime="arm-yolo26n-$version-rpi5-trixie-arm64.tar.gz"
        converter="arm_yolo26n_converter-$version-py3-none-any.whl"
        test "$(tar -tzf "$2/$runtime" --wildcards 'python/*.whl')" = "python/$converter"
        archives=("$runtime"
                  "arm-yolo26n-$version-rpi5-trixie-arm64-dev.tar.gz"
                  "arm-yolo26n-model-$version-640.tar.gz")
        files=("arm_yolo26n-$version-py3-none-manylinux_2_41_aarch64.whl"
               "$converter")
        ;;
    debian)
        deb_version=$(dpkg-parsechangelog -SVersion)
        packages=("libarm-yolo26n1_${deb_version}_arm64.deb"
                  "libarm-yolo26n-dev_${deb_version}_arm64.deb"
                  "python3-arm-yolo26n_${deb_version}_arm64.deb")
        archives=()
        files=()
        ;;
    *) echo "Usage: $0 build|debian package-directory" >&2; exit 2 ;;
esac

test "${deb_version%-*}" = "$version"
cd "$2"
for deb in "${packages[@]}"; do
    test "$(dpkg-deb -W --showformat='${Package}_${Version}_${Architecture}.deb' "$deb")" = "$deb"
done
for archive in "${archives[@]}"; do
    sha256sum "$archive" | diff -u "$archive.sha256" - >&2
    files+=("$archive" "$archive.sha256")
done
sha256sum "${packages[@]}" "${files[@]}"
