FROM debian:trixie-slim@sha256:a99cfc517144bc59b1978475ec53b46ecabec7e43635402ee5b77cc54cd1b20a
COPY debian/control /tmp/package/debian/control
RUN apt-get update \
    && apt-get install --yes --no-install-recommends build-essential ca-certificates lintian python3-opencv python3-packaging \
    && apt-get build-dep --yes --no-install-recommends /tmp/package/ \
    && rm -rf /var/lib/apt/lists/*
COPY src/runtime/cmake/dependency-archives.cmake /tmp/dependency-archives.cmake
RUN mkdir /opt/debian-inputs \
    && cmake -DYOLO26N_ARCHIVE_DIR=/opt/debian-inputs -P /tmp/dependency-archives.cmake
RUN touch /etc/arm-yolo26n-package-test-root
