# Building the YOLO26n Debian packages

Run these commands from `yolo26-raspberry-pi-5/` in a Git checkout on arm64
Trixie. Install the build tools and the dependencies listed in `debian/control`.

```sh
sudo apt-get install build-essential git ca-certificates
sudo apt-get build-dep ./
```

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

To build the binaries directly from the checkout, use `make debian`. The build
produces the shared library (`libarm-yolo26n1`), Python binding
(`python3-arm-yolo26n`), and C development files (`libarm-yolo26n-dev`).
Native applications can get their compile and link flags with
`pkg-config --cflags --libs arm-yolo26n`.

## Test the packages

Run `make test-debian` with Docker available to build and test the packages in
an arm64 Trixie environment. The target checks the offline build, runs Lintian,
installs the packages, and tests the C and Python clients.

## Build the stock model package

Run `make model-deb` to package the 640 × 640 stock export in
`dist/models/yolo26n-640/`. If that directory is absent, Make downloads the
pinned Ultralytics checkpoint and builds the export with `make model`. For an
offline build, pass `CHECKPOINT=/path/to/yolo26n.pt` or point `MODEL` at an
existing stock export. The package build verifies the exact model and manifest
against `debian/model/SHA256SUMS` before writing the Debian package.

The resulting `dist/packages/arm-yolo26n-model_0.2.0+camera1_all.deb` installs
`model.bin` and `manifest.json` in `/usr/share/arm-yolo26n/`. The model is
licensed under AGPL-3.0. Its provenance, the Arm and Ultralytics notices and
the full licence are installed in `/usr/share/doc/arm-yolo26n-model/`.
