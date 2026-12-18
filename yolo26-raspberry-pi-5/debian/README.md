# Building the YOLO26n Debian packages

Run `make debian` from `yolo26-raspberry-pi-5/` in a Git checkout on arm64 Trixie.

```sh
sudo apt-get install build-essential git ca-certificates curl
sudo apt-get build-dep ./
make debian
```

The build writes packages for the shared library (`libarm-yolo26n1`), Python
binding (`python3-arm-yolo26n`), and C development files (`libarm-yolo26n-dev`)
to the parent directory.

## Build the model package

```sh
sudo apt-get install --no-install-recommends debhelper base-files ca-certificates curl python3
make debian-model
```

For offline conversion, pass `CHECKPOINT=/path/to/yolo26n.pt`.

Find the pretrained 640 × 640 model package and archive in `dist/packages/`.

## Build the source package

Run `make debian-source` to create the source package in the parent directory.

## Test the packages

With Docker configured for arm64 Linux, run `make debian-test` to rebuild and
test the runtime packages offline. Find the packages and checksums in
`build/debian-test/`.

## Update dependencies

After changing a dependency, run `make check-licenses` with Debian's `licensecheck`.
Review the diff and update `debian/copyright` and `src/runtime/licenses/` as needed.
Save the reviewed report with `cp build/licensecheck.tsv debian/`.
