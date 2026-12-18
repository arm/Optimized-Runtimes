SHELL := /bin/bash
.DEFAULT_GOAL := help

# Shared commands and repository paths
ROOT := $(CURDIR)
DEV_VENV ?= $(ROOT)/.venv
PYTHON ?= python3
CLANG_FORMAT ?= $(DEV_VENV)/bin/clang-format
LOCK_COMPILER ?= pip-compile
TEST_PYTHONPATH := $(ROOT)/src:$(ROOT)/src/runtime/api/python:$(ROOT)
VERSION := $(strip $(file <$(ROOT)/VERSION))

# Checkpoint conversion
DEFAULT_CHECKPOINT := $(ROOT)/downloads/checkpoints/yolo26n.pt
CHECKPOINT ?= $(DEFAULT_CHECKPOINT)
CHECKPOINT_URL := https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt
override PRETRAINED_CHECKPOINT_SHA256 := 9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
CHECKPOINT_SHA256 := $(PRETRAINED_CHECKPOINT_SHA256)
RESOLUTION ?= 640
DEFAULT_MODEL_ROOT := $(ROOT)/dist/models
MODEL ?= $(DEFAULT_MODEL_ROOT)/yolo26n-$(RESOLUTION)
MODEL_VALIDATION ?= $(ROOT)/dist/models/validation/yolo26n-$(RESOLUTION).json
# GNU Make splits targets and prerequisites on unescaped spaces.
empty :=
space := $(empty) $(empty)
make_path = $(subst $(space),\ ,$(1))
# Use one Make target for relative and absolute spellings of a model path.
# abspath splits on spaces, so keep an explicit path with spaces intact.
model_target = $(if $(findstring $(space),$(1)),$(call make_path,$(1)),$(abspath $(1)))
model_dir := $(call model_target,$(MODEL))
MODEL_FILES := $(model_dir)/manifest.json $(model_dir)/model.bin

# Native runtime
RUNTIME_BUILD ?= $(ROOT)/build/runtime
RUNTIME_DIST ?= $(ROOT)/dist/runtime
DEFAULT_RUNTIME := $(RUNTIME_DIST)/lib/libarm-yolo26n.so.1
RUNTIME ?= $(DEFAULT_RUNTIME)
PACKAGE_DIST ?= $(ROOT)/dist/packages
NATIVE_API_WHEEL := arm_yolo26n-$(VERSION)-py3-none-manylinux_2_41_aarch64.whl
NATIVE_API_PACKAGE := $(PACKAGE_DIST)/$(NATIVE_API_WHEEL)
CONVERTER_PACKAGE := $(PACKAGE_DIST)/arm_yolo26n_converter-$(VERSION)-py3-none-any.whl
DEBIAN_INPUTS ?= $(ROOT)/downloads/debian
DEBIAN_OUTPUT ?= $(ROOT)/..
RELEASE_PACKAGE := $(PACKAGE_DIST)/arm-yolo26n-$(VERSION)-rpi5-trixie-arm64.tar.gz
RELEASE_DEVELOPMENT_PACKAGE := \
	$(PACKAGE_DIST)/arm-yolo26n-$(VERSION)-rpi5-trixie-arm64-dev.tar.gz
RUNTIME_RELEASE ?= yolo26-raspberry-pi-5-v$(VERSION)
RUNTIME_ARCHIVE := $(notdir $(RELEASE_PACKAGE))
RUNTIME_REPOSITORY := arm/Optimized-Runtimes
RELEASE_URL ?= https://github.com/$(RUNTIME_REPOSITORY)/releases/download/$(RUNTIME_RELEASE)
RELEASE_CACHE := downloads/runtime/$(RUNTIME_RELEASE)
RUNTIME_URL ?= $(RELEASE_URL)/$(RUNTIME_ARCHIVE)
RUNTIME_DOWNLOAD := $(RELEASE_CACHE)/$(RUNTIME_ARCHIVE)
RUNTIME_CHECKSUM := $(RUNTIME_DOWNLOAD).sha256
PYTHON_WHEEL := $(RELEASE_CACHE)/$(NATIVE_API_WHEEL)
MODEL_ARCHIVE := $(RELEASE_CACHE)/arm-yolo26n-model-$(VERSION)-640.tar.gz

# Examples
EXAMPLES_VENV ?= $(ROOT)/examples/.venv
EXAMPLES_PYTHON := $(EXAMPLES_VENV)/bin/python
DEFAULT_VIDEO := $(ROOT)/downloads/media/test-video.mp4
VIDEO ?= $(DEFAULT_VIDEO)
VIDEO_URL := https://raw.githubusercontent.com/google-ai-edge/mediapipe/0ad5a71bcdff3d756dc5b07f93765aaeb4152538/mediapipe/examples/desktop/object_detection/test_video.mp4
VIDEO_SHA256 := 710831289c00251c86eafb0b0d11cf6190fda02f95bcfaa5037511eabb5c9de8
VIDEO_OUTPUT ?= $(ROOT)/examples/video/output/detections.json
VIDEO_RENDERED ?= $(ROOT)/examples/video/output/rendered.mp4
CAMERA ?= 0
CAMERA_PREVIEW ?=
CAMERA_ARGS ?=
# The camera target stays display-independent unless the caller selects one of
# the preview backends supported by examples.picamera2.live.
ifeq ($(strip $(CAMERA_PREVIEW)),)
CAMERA_EXAMPLE := examples.picamera2.detect
else
CAMERA_EXAMPLE := examples.picamera2.live
endif

# Ultralytics benchmark
ULTRALYTICS_VENV ?= $(ROOT)/benchmarks/ultralytics/.venv
DATASET_REVISION := 97d6ea181e9dd0784db880b705e426ad23d424e1
DATASET_DIR := $(ROOT)/downloads/datasets/coco-128-by-sa-$(DATASET_REVISION)
DATASET_CONFIG := $(DATASET_DIR)/benchmark.yaml
DATA ?= $(DATASET_CONFIG)
ifeq ($(origin DATA), file)
DATA_REQUIREMENT := $(DATASET_CONFIG)
endif
SOURCE_REVISION ?= $(shell git rev-parse HEAD)
# Evidence is immutable, so each default invocation needs a fresh directory.
BENCHMARK_RUN_ID := $(shell date -u +%Y%m%dT%H%M%S%NZ)-$(shell printf '%.12s' "$(SOURCE_REVISION)")
BENCHMARK_OUTPUT ?= $(ROOT)/benchmarks/reporting/output/$(BENCHMARK_RUN_ID)

# Development checks
test_model_path = $(if $(1),$$(realpath -ms -- "$(1)"))
# An explicit native test file belongs to the caller. Otherwise Make can
# export the selected model, or the first model in a supplied test suite.
NATIVE_API_TEST_MODEL ?= $(YOLO26N_RUNTIME_API_TEST_MODEL)
NATIVE_MODEL := $(if $(MODELS),$(firstword $(subst :, ,$(MODELS))),$(MODEL))/model.bin
MODELS ?= $(ROOT)/dist/models/yolo26n-320:$(ROOT)/dist/models/yolo26n-480:$(ROOT)/dist/models/yolo26n-640:$(ROOT)/dist/models/yolo26n-800:$(ROOT)/dist/models/yolo26n-960:$(ROOT)/dist/models/yolo26n-1280
MODEL_DIRECTORIES := $(abspath $(subst :, ,$(MODELS)))
MODEL_ARTIFACTS := $(foreach model,$(MODEL_DIRECTORIES),\
	$(model)/manifest.json $(model)/model.bin)
COVERAGE_ROOT ?= $(ROOT)/build/coverage
COVERAGE_RUNTIME_BUILD ?= $(COVERAGE_ROOT)/runtime
COVERAGE_RUNTIME ?= $(COVERAGE_RUNTIME_BUILD)/libarm-yolo26n.so
PYTHON_COVERAGE_REPORT := $(COVERAGE_ROOT)/python/coverage.xml
NATIVE_COVERAGE_REPORT := $(COVERAGE_ROOT)/native/coverage.xml

.PHONY: help
help:
	@printf '%s\n' \
	  'YOLO26n Raspberry Pi 5 workflows:' \
	  '' \
	  '  make install-python' \
	  '      Install the Python API in .venv-runtime and download the pretrained model.' \
	  '' \
	  'Build and conversion:' \
	  '  make model [CHECKPOINT=/path/to/yolo26n.pt] RESOLUTION=640' \
	  '      Convert a checkpoint under dist/models/. Without CHECKPOINT, download' \
	  '      and verify the pinned official YOLO26n checkpoint.' \
	  '' \
	  '  make model-check [CHECKPOINT=/path/to/yolo26n.pt] RESOLUTION=640' \
	  '      Validate conversion and write a receipt. Without CHECKPOINT, download' \
	  '      and verify the pinned official YOLO26n checkpoint.' \
	  '' \
	  '  make runtime' \
	  '      Configure, compile, test, and write the runtime to dist/runtime/.' \
	  '  make runtime-configure' \
	  '      Configure the runtime build and fetch its pinned dependencies.' \
	  '' \
	  '  make release' \
	  '      Build the runtime, converter, and Python API release packages.' \
	  '  make test-release' \
	  '      Verify the packages built by make release debian-model.' \
	  '  make check-licenses' \
	  '      Warn if dependency licences or copyright notices have changed.' \
	  '  make debian-source' \
	  '      Prepare a self-contained Debian source package.' \
	  '  make debian' \
	  '      Build native and Python Debian packages on arm64 Trixie.' \
	  '  make debian-test' \
	  '      Build, install and test the Debian packages offline using Docker.' \
	  '  make debian-model [CHECKPOINT=/path/to/yolo26n.pt]' \
	  '      Build the Debian package and archive for the converted 640-pixel model.' \
	  '' \
	  '  make clean' \
	  '      Remove reproducible artifacts under build/ and dist/.' \
	  '' \
	  '  make requirements-lock' \
	  '      Regenerate the hash-locked Python dependency closures.' \
	  '' \
	  'Examples and benchmarks:' \
	  '  make examples' \
	  '      Install dependencies in examples/.venv and prepare a runtime and model.' \
	  '' \
	  '  make example-video' \
	  '      Write detections and a rendered MP4 under examples/video/output/.' \
	  '' \
	  '  make example-camera [CAMERA=0] [CAMERA_PREVIEW=qtgl|drm|auto]' \
	  '      Run Picamera2 detection; select CAMERA_PREVIEW for the live UI.' \
	  '' \
	  '  make ultralytics-benchmark RUNTIME=... MODEL=... DATA=...' \
	  '      Prepare a runtime, model, and Ultralytics, then run validation.' \
	  '' \
	  'Development checks:' \
	  '      The hash-locked development environment is prepared automatically.' \
	  '  make lint' \
	  '      Prepare the development environment and run repository checks.' \
	  '' \
	  '  make test-unit' \
	  '      Run unit and command-interface tests without the runtime.' \
	  '' \
	  '  make test-converter CHECKPOINT=/path/to/yolo26n.pt' \
	  '      Run checkpoint-backed converter behavior tests.' \
	  '' \
	  '  make test-native [NATIVE_API_TEST_MODEL=/path/to/model.bin]' \
	  '      Check the C ABI with a three-class fixture and one converted model.' \
	  '' \
	  '  make test-end-to-end CHECKPOINT=... RUNTIME=... MODELS=/model/320:/model/480:...' \
	  '      Run converter, runtime, and example behavior tests.' \
	  '' \
	  '  make coverage CHECKPOINT=... MODELS=/model/320:/model/480:...' \
	  '      Generate diagnostic Python and native coverage reports.'

# Python dependencies
.PHONY: requirements-lock
requirements-lock:
	PIP_CONFIG_FILE=/dev/null CUSTOM_COMPILE_COMMAND='make requirements-lock' "$(LOCK_COMPILER)" \
	  --generate-hashes --allow-unsafe --strip-extras \
	  --output-file requirements.txt requirements.in
	PIP_CONFIG_FILE=/dev/null CUSTOM_COMPILE_COMMAND='make requirements-lock' "$(LOCK_COMPILER)" \
	  --generate-hashes --allow-unsafe --strip-extras \
	  --output-file requirements-build.txt requirements-build.in
	PIP_CONFIG_FILE=/dev/null CUSTOM_COMPILE_COMMAND='make requirements-lock' "$(LOCK_COMPILER)" \
	  --generate-hashes --allow-unsafe --strip-extras \
	  --output-file requirements-dev.txt requirements-dev.in
	PIP_CONFIG_FILE=/dev/null CUSTOM_COMPILE_COMMAND='make requirements-lock' "$(LOCK_COMPILER)" \
	  --generate-hashes --allow-unsafe --strip-extras \
	  --output-file requirements-lock.txt requirements-lock.in
	PIP_CONFIG_FILE=/dev/null CUSTOM_COMPILE_COMMAND='make requirements-lock' "$(LOCK_COMPILER)" \
	  --generate-hashes --allow-unsafe --strip-extras \
	  --output-file benchmarks/ultralytics/requirements.txt \
	  benchmarks/ultralytics/requirements.in

# Cleanup
.PHONY: clean
clean:
	@printf 'Removing reproducible artifacts:\n  %s\n  %s\n' "$(ROOT)/build" "$(ROOT)/dist"
	@cmake -E remove_directory "$(ROOT)/build"
	@cmake -E remove_directory "$(ROOT)/dist"

# Checkpoint conversion
.PHONY: model model-check
model: $(MODEL_FILES)
	@printf 'Model ready: %s\n' "$(MODEL)"

model-check: $(CHECKPOINT)
	PYTHONPATH="$(ROOT)/src" "$(PYTHON)" -m converter.validate \
	  --checkpoint "$(CHECKPOINT)" \
	  --resolution "$(RESOLUTION)" \
	  --output "$(MODEL_VALIDATION)"

# Runtime
.PHONY: runtime-configure runtime
runtime-configure:
	cmake -S src/runtime -B "$(RUNTIME_BUILD)" \
	  -DCMAKE_BUILD_TYPE=Release

# Native test goals require a current model. Plain runtime and release builds
# run CTest offline with whatever model is already available.
ifneq ($(filter test-native test-end-to-end,$(MAKECMDGOALS)),)
ifeq ($(NATIVE_API_TEST_MODEL),)
runtime: $(call model_target,$(NATIVE_MODEL))
runtime: NATIVE_API_TEST_MODEL := $(NATIVE_MODEL)
endif
endif

runtime: runtime-configure
	cmake --build "$(RUNTIME_BUILD)" \
	  --target arm_yolo26n yolo26n_runtime_api_test yolo26n_static_link_test --parallel
	YOLO26N_RUNTIME_API_TEST_MODEL="$(call test_model_path,$(or $(NATIVE_API_TEST_MODEL),$(wildcard $(NATIVE_MODEL))))" \
	  ctest --test-dir "$(RUNTIME_BUILD)" --output-on-failure --no-tests=error
	cmake --install "$(RUNTIME_BUILD)" --prefix "$(RUNTIME_DIST)" --component runtime

# Release packaging
# CMake owns the dependency revisions and verifies their hashes.
.PHONY: _debian-inputs debian debian-source debian-test debian-model
_debian-inputs:
	install -d "$(DEBIAN_INPUTS)"
	cmake -DYOLO26N_ARCHIVE_DIR="$(DEBIAN_INPUTS)" -P src/runtime/cmake/dependency-archives.cmake

license_reports := $(patsubst src/runtime/licenses/%/LICENSE,build/licenses/%.tsv,\
                     $(wildcard src/runtime/licenses/*/LICENSE))
.PHONY: check-licenses
check-licenses: $(license_reports)
	@set -o pipefail; export LC_ALL=C; \
	  awk -F'\t' '{sub("/.*", "", $$1); print}' OFS='\t' $^ | sort -u > build/licensecheck.tsv
	@diff -u debian/licensecheck.tsv build/licensecheck.tsv || \
	  { test $$? -eq 1 && echo '::warning::Dependency licences or notices changed. Review debian/copyright.'; }

build/licenses/%.tsv: _debian-inputs
	@mkdir -p "$(@D)"
	@set -eo pipefail; work=$$(mktemp -d); trap 'rm -rf "$$work"' EXIT; \
	  mkdir "$$work/$*"; \
	  tar -xzf "$(DEBIAN_INPUTS)/$*.tar.gz" --strip-components=1 -C "$$work/$*"; \
	  cd "$$work"; export LC_ALL=C; \
	  licensecheck -r --machine --copyright --shortname-scheme=debian,spdx \
	    --check=. --ignore='\.log$$' "$*" | sort > "$(ROOT)/$@"

debian: _debian-inputs
	DEBIAN_INPUTS="$(DEBIAN_INPUTS)" YOLO26N_LICENSE_FILE="$(ROOT)/../LICENSE" \
	  dpkg-buildpackage --build=binary --no-sign

debian-source: _debian-inputs
	@set -o pipefail; git ls-files -z | debian/build-source "$(DEBIAN_INPUTS)" "$(DEBIAN_OUTPUT)"

# Acquire dependencies in the image, then disable network access for the build and install.
debian-test:
	mkdir -p "$(ROOT)/build/debian-test"
	@set -eu -o pipefail; image=$$(docker build --quiet --platform linux/arm64 \
	  --file debian/tests/Dockerfile .); \
	  git ls-files -z | docker run --rm -i --network none --platform linux/arm64 \
	    --mount "type=bind,source=$(ROOT)/..,target=/checkout,readonly" \
	    --mount "type=bind,source=$(ROOT)/build/debian-test,target=/output" \
	    --workdir /checkout/yolo26-raspberry-pi-5 "$$image" \
	    bash debian/tests/offline /opt/debian-inputs /output

# The package always uses the 640-pixel export, even when other goals use MODEL.
packaged_model := $(DEFAULT_MODEL_ROOT)/yolo26n-640
ifneq ($(filter debian-model,$(MAKECMDGOALS)),)
packaged_dir := $(call model_target,$(packaged_model))
ifeq ($(model_dir),$(packaged_dir))
ifneq ($(RESOLUTION),640)
$(error $(packaged_model) is reserved for the 640-pixel export. Omit MODEL)
endif
endif

# A converted model can be packaged offline without its original checkpoint.
ifeq ($(wildcard $(packaged_dir)/.),)
debian-model: $(packaged_dir)/model.bin
$(packaged_dir)/model.bin $(packaged_dir)/manifest.json: | _pretrained-checkpoint
else ifneq ($(origin CHECKPOINT),file)
debian-model: _pretrained-checkpoint
endif
endif

.PHONY: _pretrained-checkpoint
_pretrained-checkpoint: $(call make_path,$(CHECKPOINT))
	@printf '%s  %s\n' "$(PRETRAINED_CHECKPOINT_SHA256)" "$(CHECKPOINT)" | sha256sum --check

debian-model:
	debian/build-model "$(packaged_model)" "$(PACKAGE_DIST)"

.PHONY: release
release: runtime _release-converter _release-native-api
	@# The runtime archive combines CMake's runtime and the converter wheel.
	@# The development archive contains CMake's header and linker name. A staging
	@# directory keeps those layouts separate and makes publication into
	@# dist/packages atomic.
	@set -eu; staging="$$(mktemp -d --tmpdir="$(PACKAGE_DIST)" .release.XXXXXX)"; \
	  trap 'rm -rf -- "$$staging"' EXIT; \
	  mkdir "$$staging/runtime" "$$staging/development"; \
	  cmake --install "$(RUNTIME_BUILD)" --prefix "$$staging/runtime" \
	    --component runtime; \
	  cmake --install "$(RUNTIME_BUILD)" --prefix "$$staging/development" \
	    --component development; \
	  install --directory "$$staging/runtime/python"; \
	  install --mode 0644 "$(CONVERTER_PACKAGE)" \
	    "$$staging/runtime/python/"; \
	  tar --create --gzip --file "$$staging/$(notdir $(RELEASE_PACKAGE))" \
	    --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
	    --directory "$$staging/runtime" lib python share; \
	  tar --create --gzip \
	    --file "$$staging/$(notdir $(RELEASE_DEVELOPMENT_PACKAGE))" \
	    --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner \
	    --directory "$$staging/development" include lib; \
	  cd "$$staging"; \
	  sha256sum "$(notdir $(RELEASE_PACKAGE))" \
	    > "$(notdir $(RELEASE_PACKAGE)).sha256"; \
	  sha256sum "$(notdir $(RELEASE_DEVELOPMENT_PACKAGE))" \
	    > "$(notdir $(RELEASE_DEVELOPMENT_PACKAGE)).sha256"; \
	  mv "$(notdir $(RELEASE_PACKAGE))" "$(notdir $(RELEASE_PACKAGE)).sha256" \
	    "$(notdir $(RELEASE_DEVELOPMENT_PACKAGE))" \
	    "$(notdir $(RELEASE_DEVELOPMENT_PACKAGE)).sha256" "$(PACKAGE_DIST)/"

# These targets build only repository source. They neither install nor resolve
# dependencies; callers provide the hash-locked build environment defined by
# requirements-build.txt. CI installs that environment with --require-hashes.
.PHONY: _release-converter
_release-converter: _dev
	mkdir -p "$(PACKAGE_DIST)"
	@# Give setuptools a self-contained project without writing build state into
	@# the converter source directory or duplicating the repository version.
	@staging="$$(mktemp -d)"; \
	  trap 'rm -rf -- "$$staging"' EXIT; \
	  cp src/converter/*.py src/converter/pyproject.toml \
	    src/converter/VERSION "$$staging/"; \
	  install --mode 0644 "$(ROOT)/../LICENSE" "$$staging/LICENSE"; \
	  PIP_CONFIG_FILE=/dev/null "$(DEV_VENV)/bin/python" -m pip wheel \
	    --no-deps --no-build-isolation --wheel-dir "$(PACKAGE_DIST)" "$$staging"

.PHONY: _release-native-api
_release-native-api: runtime _dev
	@# Package CMake's library; auditwheel checks Linux compatibility.
	@set -eu; staging="$$(mktemp -d)"; \
	  trap 'rm -rf -- "$$staging"' EXIT; \
	  mkdir -p "$(PACKAGE_DIST)"; \
	  ARM_YOLO26N_RUNTIME_DIR="$(RUNTIME_DIST)" PIP_CONFIG_FILE=/dev/null \
	    "$(DEV_VENV)/bin/python" -m pip wheel --no-deps --no-build-isolation \
	    --wheel-dir "$$staging/unrepaired" .; \
	  PATH="$(DEV_VENV)/bin:$$PATH" "$(DEV_VENV)/bin/python" -m auditwheel repair --only-plat \
	    --plat manylinux_2_41_aarch64 --wheel-dir "$(PACKAGE_DIST)" \
	    "$$staging/unrepaired/arm_yolo26n-$(VERSION)-py3-none-linux_aarch64.whl"; \
	  test -f "$(NATIVE_API_PACKAGE)"

# Release downloads
asset_url = $(RELEASE_URL)/$(@F)
$(RUNTIME_DOWNLOAD): asset_url = $(RUNTIME_URL)
$(RUNTIME_CHECKSUM): asset_url = $(RUNTIME_URL).sha256
$(RUNTIME_DOWNLOAD) $(RUNTIME_CHECKSUM) $(PYTHON_WHEEL) $(MODEL_ARCHIVE) $(MODEL_ARCHIVE).sha256:
	@mkdir -p "$(@D)"
	@printf 'Downloading %s\n' "$(@F)"
	@curl --fail --location --silent --show-error "$(asset_url)" --output "$@.tmp"
	@mv "$@.tmp" "$@"

# Keep the released model separate from custom conversions in dist/models/.
.PHONY: install-python
install-python: $(PYTHON_WHEEL) dist/yolo26n-640
	@cd dist/yolo26n-640 && sha256sum --check "$(ROOT)/debian/model/SHA256SUMS"
	@"$(PYTHON)" -m venv .venv-runtime
	@.venv-runtime/bin/python -m pip install "$(PYTHON_WHEEL)"
	@printf 'Python API ready:\n  .venv-runtime/bin/python my_script.py\n  model="dist/yolo26n-640"\n'

# Keep the verified export. Let Make discard the archive even on failure.
.INTERMEDIATE: $(MODEL_ARCHIVE) $(MODEL_ARCHIVE).sha256
dist/yolo26n-640: $(MODEL_ARCHIVE) $(MODEL_ARCHIVE).sha256
	@cd "$(RELEASE_CACHE)" && sha256sum --check "$(notdir $(MODEL_ARCHIVE)).sha256"
	@mkdir -p dist
	@set -eu; staging="$$(mktemp -d dist/.model.XXXXXX)"; \
	  trap 'rm -rf -- "$$staging"' EXIT; \
	  tar -xzf "$(MODEL_ARCHIVE)" -C "$$staging"; \
	  (cd "$$staging" && sha256sum --quiet --check "$(ROOT)/debian/model/SHA256SUMS"); \
	  mv -T "$$staging" "$@"

# Examples
.PHONY: examples example-video example-camera
examples: $(RUNTIME) $(MODEL_FILES) \
    $(EXAMPLES_VENV)/pyvenv.cfg
	@printf 'Examples ready:\n  runtime: %s\n  model: %s\n  environment: %s\n' \
	  "$(RUNTIME)" "$(MODEL)" "$(EXAMPLES_VENV)"

$(EXAMPLES_VENV)/pyvenv.cfg: requirements-build.txt requirements.txt pyproject.toml \
    $(wildcard src/runtime/api/python/arm_yolo26n/*.py)
	@# Picamera2 is installed by Raspberry Pi OS, so camera examples must see system packages.
	"$(PYTHON)" -m venv --system-site-packages "$(EXAMPLES_VENV)"
	PIP_CONFIG_FILE=/dev/null "$(EXAMPLES_PYTHON)" -m pip install --require-hashes \
	  --requirement requirements-build.txt --requirement requirements.txt
	PIP_CONFIG_FILE=/dev/null "$(EXAMPLES_PYTHON)" -m pip install \
	  --no-deps --no-build-isolation "$(ROOT)"

$(DEFAULT_CHECKPOINT):
	@printf 'No checkpoint was supplied; downloading the pinned checkpoint to:\n  %s\n' "$@"
	mkdir -p "$(@D)"
	curl --fail --location --show-error "$(CHECKPOINT_URL)" --output "$@.tmp"
	echo "$(CHECKPOINT_SHA256)  $@.tmp" | sha256sum --check
	mv "$@.tmp" "$@"

# A source build and a release download establish the same runtime path. Attach
# the download rules only when no usable source-built distribution is present.
ifneq ($(shell test -f "$(DEFAULT_RUNTIME)" && printf present),present)
$(DEFAULT_RUNTIME): $(RUNTIME_DOWNLOAD) $(RUNTIME_CHECKSUM)
	@test ! -e "$(RUNTIME_DIST)" || { \
	  printf 'runtime distribution is incomplete: %s\n' "$(RUNTIME_DIST)" >&2; exit 2; \
	}
	@cd "$(dir $(RUNTIME_DOWNLOAD))" && sha256sum --check "$(notdir $(RUNTIME_CHECKSUM))"
	@mkdir -p "$(dir $(RUNTIME_DIST))"
	@staging="$$(mktemp -d --tmpdir="$(dir $(RUNTIME_DIST))" .runtime.XXXXXX)"; \
	  trap 'rm -rf -- "$$staging"' EXIT; \
	  tar --extract --gzip --file "$(RUNTIME_DOWNLOAD)" --directory "$$staging"; \
	  test -f "$$staging/lib/libarm-yolo26n.so.1"; \
	  mv "$$staging" "$(RUNTIME_DIST)"
endif

# One converter invocation publishes these two model artifacts together.
$(MODEL_FILES) &: $(call make_path,$(CHECKPOINT))
	PYTHONPATH="$(ROOT)/src" "$(PYTHON)" -m converter.export_yolo26n \
	  --checkpoint "$(CHECKPOINT)" --resolution "$(RESOLUTION)" --output-dir "$(MODEL)"

# Build missing models whose default directory names identify their resolution.
model_pattern := $(call model_target,$(DEFAULT_MODEL_ROOT))/yolo26n-%
$(model_pattern)/manifest.json $(model_pattern)/model.bin &: $(call make_path,$(CHECKPOINT))
	PYTHONPATH="$(ROOT)/src" "$(PYTHON)" -m converter.export_yolo26n \
	  --checkpoint "$(CHECKPOINT)" --resolution "$*" --output-dir "$(@D)"

$(DEFAULT_VIDEO):
	mkdir -p "$(@D)"
	curl --fail --location --show-error "$(VIDEO_URL)" --output "$@.tmp"
	echo "$(VIDEO_SHA256)  $@.tmp" | sha256sum --check
	mv "$@.tmp" "$@"

example-video: examples $(VIDEO)
	"$(EXAMPLES_PYTHON)" -m examples.video.detect \
	  --runtime "$(RUNTIME)" --model "$(MODEL)" --video "$(VIDEO)" \
	  --output "$(VIDEO_OUTPUT)" --frames 200
	"$(EXAMPLES_PYTHON)" -m examples.video.render \
	  --video "$(VIDEO)" --detections "$(VIDEO_OUTPUT)" --output "$(VIDEO_RENDERED)"
	@printf 'Video example complete:\n  detections: %s\n  rendered video: %s\n' \
	  "$(VIDEO_OUTPUT)" "$(VIDEO_RENDERED)"

example-camera: examples
	"$(EXAMPLES_PYTHON)" -m $(CAMERA_EXAMPLE) --runtime "$(RUNTIME)" \
	  --model "$(MODEL)" --camera "$(CAMERA)"$(if $(CAMERA_PREVIEW), --preview "$(CAMERA_PREVIEW)") $(CAMERA_ARGS)

# Ultralytics benchmark
# Recreate the benchmark environment only when one of its installed inputs
# changes. pyvenv.cfg is the completion artifact created by Python itself.
$(ULTRALYTICS_VENV)/pyvenv.cfg: benchmarks/ultralytics/patch.sh \
    benchmarks/ultralytics/requirements.txt requirements-build.txt \
    pyproject.toml VERSION \
    benchmarks/ultralytics/arm_yolo26n_pi5_backend.py \
    benchmarks/ultralytics/patches/ultralytics-8.4.108-arm-yolo26-pi5.patch \
    $(wildcard src/runtime/api/python/arm_yolo26n/*.py)
	./benchmarks/ultralytics/patch.sh "$(ULTRALYTICS_VENV)"

$(DATASET_CONFIG): benchmarks/ultralytics/download_dataset.sh
	@printf 'Downloading coco-128-by-sa dataset revision %s\n' "$(DATASET_REVISION)"
	./benchmarks/ultralytics/download_dataset.sh \
	  "$(DATASET_REVISION)" "$(DATASET_DIR)"

.PHONY: ultralytics-benchmark
ultralytics-benchmark: $(RUNTIME) $(MODEL_FILES) \
    $(ULTRALYTICS_VENV)/pyvenv.cfg $(DATA_REQUIREMENT)
	"$(PYTHON)" -m benchmarks.ultralytics.benchmark \
	  --runtime "$(RUNTIME)" \
	  --model "$(MODEL)" \
	  --data "$(DATA)" \
	  --venv "$(ULTRALYTICS_VENV)" \
	  --output-dir "$(BENCHMARK_OUTPUT)" \
	  --revision "$(SOURCE_REVISION)" \
	  -- $(YOLO_ARGS)

# Development checks
.PHONY: _dev lint test-unit test-converter test-native test-end-to-end test-release coverage
_dev: $(DEV_VENV)/pyvenv.cfg

# pyvenv.cfg is created by venv itself, so it can mark a completed environment
# without adding a repository-specific stamp file. A newer lock rebuilds it.
$(DEV_VENV)/pyvenv.cfg: requirements-dev.txt
	@cmake -E remove_directory "$(DEV_VENV)"
	python3 -m venv "$(DEV_VENV)"
	PIP_CONFIG_FILE=/dev/null "$(DEV_VENV)/bin/python" -m pip install --require-hashes \
	  --requirement requirements-dev.txt

# Development targets use the locked repository environment by default. A
# command-line PYTHON still takes precedence for CI or another managed setup.
lint test-unit test-converter test-end-to-end coverage: PYTHON := $(DEV_VENV)/bin/python

lint: _dev
	@# clang-format verifies the C and C++ source formatting.
	@find src/runtime -type f \
	  \( -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.inc' \) \
	  -exec "$(CLANG_FORMAT)" --dry-run --Werror {} +
	@# Ruff's formatter verifies the Python source formatting.
	"$(PYTHON)" -m ruff format --check src/converter src/runtime/api/python/arm_yolo26n \
	  benchmarks examples tests
	@# Ruff's linter detects Python correctness, style, and import problems.
	"$(PYTHON)" -m ruff check src/converter src/runtime/api/python/arm_yolo26n \
	  benchmarks examples tests
	@# Import Linter enforces the converter's declared dependency direction.
	PYTHONPATH="$(ROOT)/src" "$(PYTHON)" -c \
	  'from importlinter.cli import lint_imports; raise SystemExit(lint_imports(no_cache=True))'
	@# Mypy checks consistency between the declared Python types and their uses.
	"$(PYTHON)" -m mypy
	@# Vulture reports Python functions, classes, and variables that are never used.
	"$(PYTHON)" -m vulture
	@# Bash parses every benchmark shell script without executing it.
	@find benchmarks/ultralytics -maxdepth 1 -type f -name '*.sh' -exec bash -n {} +
	@# Python's JSON parser verifies the checked-in JSON documents.
	@shopt -s nullglob; for document in src/converter/*.json benchmarks/reporting/*.json; do \
	  "$(PYTHON)" -m json.tool "$$document" >/dev/null; \
	done
	@# Git detects whitespace errors introduced by the current change.
	git diff --check

test-unit: _dev
	PYTHONPATH="$(TEST_PYTHONPATH)" "$(PYTHON)" -m pytest tests/unit

test-converter: _dev $(CHECKPOINT)
	PYTHONPATH="$(TEST_PYTHONPATH)" YOLO26N_CHECKPOINT="$(CHECKPOINT)" \
	  "$(PYTHON)" -m pytest tests/converter

test-native: runtime
	"$(PYTHON)" tests/make_native_fixture.py "$(RUNTIME_BUILD)/three-class.bin"
	YOLO26N_RUNTIME_API_TEST_MODEL="$(call test_model_path,$(RUNTIME_BUILD))/three-class.bin" \
	  ctest --test-dir "$(RUNTIME_BUILD)" --output-on-failure --no-tests=error \
	    --tests-regex '^yolo26n_runtime_api_behavior$$'

test-end-to-end: _dev $(MODEL_ARTIFACTS) test-converter test-native
	PYTHONPATH="$(TEST_PYTHONPATH)" \
	  YOLO26N_E2E_RUNTIME="$(RUNTIME)" YOLO26N_E2E_MODELS="$(MODELS)" \
	  "$(PYTHON)" -m pytest tests/end_to_end

test-release:
	bash tests/test_release.sh "$(PACKAGE_DIST)" "$(RUNTIME_DIST)"

coverage: _dev $(CHECKPOINT) $(MODEL_ARTIFACTS)
	@# Build the runtime with coverage instrumentation and discard stale counters.
	cmake -S src/runtime -B "$(COVERAGE_RUNTIME_BUILD)" \
	  -DCMAKE_BUILD_TYPE=Debug -DYOLO26N_ENABLE_COVERAGE=ON
	cmake --build "$(COVERAGE_RUNTIME_BUILD)" \
	  --target arm_yolo26n yolo26n_runtime_api_test yolo26n_static_link_test --parallel
	find "$(COVERAGE_RUNTIME_BUILD)/CMakeFiles/arm_yolo26n_objects.dir" -name '*.gcda' -delete
	YOLO26N_RUNTIME_API_TEST_MODEL="$(call test_model_path,$(or $(NATIVE_API_TEST_MODEL),$(firstword $(MODEL_DIRECTORIES))/model.bin))" \
	  ctest --test-dir "$(COVERAGE_RUNTIME_BUILD)" --output-on-failure
	@# Run the public Python behavior suites against the instrumented runtime.
	mkdir -p "$(dir $(PYTHON_COVERAGE_REPORT))" "$(dir $(NATIVE_COVERAGE_REPORT))"
	"$(PYTHON)" -m coverage erase
	PYTHONPATH="$(TEST_PYTHONPATH)" \
	  YOLO26N_CHECKPOINT="$(CHECKPOINT)" \
	  YOLO26N_E2E_RUNTIME="$(COVERAGE_RUNTIME)" \
	  YOLO26N_E2E_MODELS="$(MODELS)" \
	  "$(PYTHON)" -m coverage run -m pytest tests/unit tests/converter tests/end_to_end
	@# Write one machine-readable report for each implementation language.
	"$(PYTHON)" -m coverage combine
	"$(PYTHON)" -m coverage report
	"$(PYTHON)" -m coverage xml -o "$(PYTHON_COVERAGE_REPORT)"
	"$(PYTHON)" -m gcovr --root "$(ROOT)" --filter "$(ROOT)/src/runtime/" \
	  --exclude-unreachable-branches --exclude-throw-branches \
	  "$(COVERAGE_RUNTIME_BUILD)/CMakeFiles/arm_yolo26n_objects.dir" \
	  --txt - --cobertura "$(NATIVE_COVERAGE_REPORT)"
