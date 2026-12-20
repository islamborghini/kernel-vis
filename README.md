# KernelVis

KernelVis is a local CUDA workbench for reading, revising, and benchmarking kernels. It places a source editor, a source-linked execution graph, and correctness and timing results in one view.

## Start the workbench

Run the following from the repository root with Python 3.10 or later, then open [the local workbench](http://127.0.0.1:8765/).

```sh
python3 kernelvis.py serve
```

Open a bundled example or add a CUDA source file with the **+** icon next to **Workspace**. Select a stage in the execution graph to jump to its source lines. Save an edit with **Save snapshot**, then use the snapshot history and **Baseline diff** to compare revisions. The workbench stores drafts and snapshots in the current browser. Download source files to keep them in your Git workflow.

The workbench runs without CUDA. The graph displays up to 256 stages from the first `__global__` kernel in source order. It groups stages inside loops and shows how each thread advances through the iterations, with pass counts and reduction rounds where the source and configured launch make them resolvable. Select a stage to see the exact operand, its inferred memory pattern, and potential hotspots. Memory patterns model the first warp and first loop pass. Select **Focus graph** for more room to inspect long kernels. The editor opens sources up to 500,000 UTF-16 code units and analyzes sources up to 250,000. The bundled sample timings are marked as demo data.

## Run a benchmark

On a machine with an NVIDIA GPU, a compatible driver, and `nvcc` on `PATH`, run the bundled transpose benchmark in a terminal.

```sh
python3 kernelvis.py bench web/examples/transpose_tiled.cu
```

The transpose harness checks every output element against a CPU reference using deterministic pseudorandom input at 1 × 1, 31 × 33, 257 × 129, and 4096 × 2048. It runs the 31 × 33 case with a second seed. It measures FP32 transpose on a 4096 × 2048 input against an independent naive CUDA implementation. It warms up both versions and alternates their order across 15 timing samples. Each sample is the mean of 20 launches measured with CUDA events. Timings exclude allocation and host/device copies. The workbench displays the median and median absolute deviation of the samples.

The workbench picks up completed runs from the local server and associates them with their exact UTF-8 source. To measure an edit, download the edited source and pass its path to the CLI. You can compare it with a previous source file using `--baseline`.

```sh
python3 kernelvis.py bench web/examples/transpose_tiled.cu \
  --baseline web/examples/transpose_unpadded.cu \
  --name "Padded shared tile" \
  --note "Added one column of padding to shared memory"
```

The name and note appear with the run. Pass `--parent-id` to associate the report with a preceding workbench revision. For a measurement made on another machine, add `--output report.json`, copy that file to the workbench machine, and select **Import report**. Both the report and the CLI output include the kernel source. Store private sources, harnesses, and exports in the ignored `.kernelvis/` directory or outside the checkout.

## Benchmark another kernel

The default harness expects this entry point. It launches 32 × 32 tiles with 32 × 8 threads per block.

```cpp
extern "C" __global__ void transpose(
    const float* input, float* output, int width, int height);
```

For a different interface, such as the bundled reduction or softmax examples, supply a harness with the corresponding build, launch, correctness, and timing logic.

```sh
python3 kernelvis.py bench ./candidate.cu --harness ./check_candidate.py
```

The runner passes the harness one argument, the path to a temporary copy of the candidate source. It also sets `KERNELVIS_SOURCE_DIR` to the original file's directory for resolving local includes. Python scripts ending in `.py` run under the runner's interpreter. Other harnesses must be executable. The harness must exit successfully and write one JSON object to stdout. Write diagnostics to stderr. An example result follows.

```json
{
  "gpu": "NVIDIA GPU model",
  "shape": "4096 × 2048",
  "dtype": "FP32",
  "correct": true,
  "samplesUs": [41.2, 40.9, 41.1],
  "baselineName": "Reference",
  "baselineUs": [118.4, 119.2, 118.7]
}
```

Use finite, positive microsecond timings. For a completed run with incorrect output, set `correct` to `false` and use an empty `samplesUs` array. The baseline fields are optional. If the CLI receives `--baseline`, it runs the same harness on that source and requires a correct result with the same GPU, shape, and data type.

The CLI writes a versioned JSON report to stdout and publishes a copy under `.kernelvis/reports/`. It exits with status 0 after a correct result, 1 after a reportable correctness failure, or 2 after a build, execution, validation, or publication error. Timings apply to the workload and conditions reported by the harness. Source binding covers the candidate file, while headers and other dependencies remain the harness's responsibility.

The server binds to loopback and serves static files and read-only reports. Benchmarking runs through the local CLI. The harness and compiled kernel run with your account's permissions, so review both before executing them.

## Development checks

```sh
python3 -m unittest discover -s tests -v
node --test tests/*.test.mjs
```

The Python tests use fixture results to verify report publication, export, and retrieval. The JavaScript tests require Node.js 22.7 or later. To check CUDA correctness and collect real timings, run the transpose benchmark on an NVIDIA machine.
