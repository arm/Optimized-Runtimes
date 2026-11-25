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

## Build a separate model package

To distribute converted weights you have permission to redistribute, supply the
converted model directory and its licence or copyright notice.

```sh
make model-deb MODEL=/path/to/converted-model MODEL_LICENSE=/path/to/model-copyright
```

The target validates `model.bin` and `manifest.json` and creates
`dist/packages/arm-yolo26n-models_*.deb`. It installs the files under
`/usr/share/arm-yolo26n/`. Set `MODEL_PACKAGE_VERSION` to a higher version
when updating the model. The weights have their own licence terms.
