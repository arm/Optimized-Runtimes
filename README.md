# Arm Optimized Runtimes

This repository contains Arm-optimized inference runtimes for supported models
and target platforms. Each runtime is self-contained in its own directory with
its build, conversion, examples, benchmarks, tests, and release documentation.

## Available runtimes

| Runtime | Target | Task | Source |
| --- | --- | --- | --- |
| YOLO26n | Raspberry Pi 5 | Object detection | [yolo26-raspberry-pi-5](yolo26-raspberry-pi-5/) |

Open a runtime directory for its prerequisites and commands. Run that runtime's
`make` targets from within its directory.

Maintainers can compare unmerged YOLO26n commits with the
[manual Raspberry Pi comparison workflow](ci/pi5_runtime/README.md).
