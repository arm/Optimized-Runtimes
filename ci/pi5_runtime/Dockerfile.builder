# This outer CodeBuild image contains the trusted workload recipe. The selected
# runtime source runs only in the separate credentialless ARM64 containers.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
USER root
COPY ci/pi5_runtime/package_build.py /opt/runtime-comparison/workload/package_build.py
RUN chmod 0755 /opt/runtime-comparison/workload/package_build.py
