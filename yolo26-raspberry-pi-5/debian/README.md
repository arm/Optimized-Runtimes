# Building the YOLO26n Debian packages

Run `make debian` from `yolo26-raspberry-pi-5/` in a Git checkout on arm64
Trixie. First install the build tools and dependencies listed in `debian/control`.

```sh
sudo apt-get install build-essential git ca-certificates curl
sudo apt-get build-dep ./
make debian
```

The build writes packages for the shared library (`libarm-yolo26n1`), Python
binding (`python3-arm-yolo26n`), and C development files (`libarm-yolo26n-dev`)
to the parent directory.

## Build the source package

`make debian-source` prepares the pinned dependency archives and writes the source
package to the parent directory. For version `0.2.0-1`, hand off all three files together.

- `arm-yolo26n_0.2.0-1.dsc` describes the source package and its checksums.
- `arm-yolo26n_0.2.0.orig.tar.xz` contains the upstream source and pinned dependencies.
- `arm-yolo26n_0.2.0-1.debian.tar.xz` contains the Debian packaging.

After installing the build dependencies, unpack and rebuild in an empty directory.
The unpacked source includes the archives CMake needs for an offline build.

```sh
dpkg-source -x /path/to/arm-yolo26n_0.2.0-1.dsc source
(cd source && dpkg-buildpackage --build=binary --no-sign)
```

After changing a pinned dependency, run `make debian-copyright` and review the
diff. This updates the copyright holders and years for the bundled archives.
The source and binary builds show a diff and stop if those fields are stale.

## Test the packages

Run `make debian-test` with Docker available to build and test the packages in
an arm64 Trixie environment. The target checks the offline build, runs Lintian,
installs the packages, tests the C and Python clients, and purges the packages.

## Build the model package

Run `make debian-model` to package the converted 640 × 640 YOLO26n model in
`dist/models/yolo26n-640/`. If that directory is absent, Make uses `curl` to
download the pinned version of Ultralytics' pretrained `yolo26n.pt` checkpoint
and converts it using the same rule as `make model`.

For an offline build, pass `CHECKPOINT=/path/to/yolo26n.pt` or point `MODEL` at
an existing 640 × 640 conversion of that checkpoint.

The build requires debhelper compatibility level 13 and
`/usr/share/common-licenses/AGPL-3.0`, supplied by `base-files` since Debian
13.7 (`13.8+deb13u7`). It verifies the model and manifest against
`debian/model/SHA256SUMS` and writes both `arm-yolo26n-model_0.2.0-1_all.deb`
and `arm-yolo26n-model-0.2.0-640.tar.gz` to `dist/packages/`.

## Install the packages

From the directory containing the matching release files, install the system
Python binding, native library, and converted model on the Pi. APT installs NumPy
and OpenCV as dependencies. Omit the model package if you have your own converted model.

```sh
sudo apt install ./libarm-yolo26n1_*.deb ./python3-arm-yolo26n_*.deb \
  ./arm-yolo26n-model_*.deb
```

If you maintain an APT repository, publish the matching packages together so
APT can resolve dependencies. If the Pi already uses a repository carrying
these packages, install them by name with
`sudo apt install python3-arm-yolo26n arm-yolo26n-model`.

The model package installs `model.bin` and `manifest.json` in
`/usr/share/arm-yolo26n/`. The full AGPL-3.0 licence is in
`/usr/share/doc/arm-yolo26n-model/copyright`.

For C or C++ development, install `libarm-yolo26n-dev` and get the compile
and link flags with `pkg-config --cflags --libs arm-yolo26n`.
