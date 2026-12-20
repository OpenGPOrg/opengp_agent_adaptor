# Testing and release checks

[Documentation](README.md) · [Deployment](deployment.md) · [Troubleshooting](troubleshooting.md)

## Run the suites

Run from this directory with the graph extra installed.

```sh
python -m unittest discover -s tests -v
# Optional Linux C++ contract test with the adjacent engine checkout
sh scripts/test_executor.sh
# Opt in to actual inference against the configured head
OPENGP_LIVE=1 python -m unittest discover -s tests -p test_live.py -v
```

The contract test compiles the executor's actual request helpers, tool parser, Qwen prompt template and response serializer into a temporary binary. It substitutes deterministic generated text and requires no GGUF. Set `OPENGP_SOURCE` to override the source path. Run the live suite once per topology. Record the engine revision, GGUF, session context, layer assignments and probe timings. A successful offline test alone does not establish network or worker reliability.

## What the checks establish

| Check | Evidence | Remaining dependency |
| --- | --- | --- |
| [Python suite](../tests/test_adapter.py) | Mock HTTP validates history, schemas, errors, streaming, cancellation, budgets and graph routing. | Real server behavior |
| [Executor contract](../tests/executor_contract.cpp) | A LangGraph turn passes through the C++ request helpers, parser, Qwen template and serializer. | Real model and transport |
| [Probe](../scripts/probe.py) | A fresh six-digit stock count must appear in the next response with no additional tool call. | Model compliance and a healthy session |
| [Live suite](../tests/test_live.py) | Exercises the probe, calculator and async text stream against the selected head. | Separate runs on each topology |

Default test discovery skips the C++ and live checks unless explicitly enabled. The C++ script needs a C++17 compiler and a linker supporting `--gc-sections`. It cleans up its temporary binary on exit.

## Verification status for 0.1.0

The initial implementation passed 13 Python tests and one C++ contract test. A separate local CPU harness used the OpenGP engine at `cfedfeb` with `qwen2.5-1.5b-instruct-q4_k_m.gguf`. The calculator returned 37,500 and the stock probe reproduced the generated value. HTTP was simulated in that harness. The coordinator planner was exercised with one and two candidate nodes.

**Live single-node HTTP and multi-node libp2p inference remain unverified.** The original sandbox blocked sockets. The local harness was temporary. Use the committed live tests to qualify a deployment.

## Record a deployment run

Capture the adapter version, engine commit, GGUF filename and checksum, configured and effective context, session ID, transport and layer assignment. Record the probe’s two model durations, tool duration and total time separately. Compare repeated runs on the same model and prompts. Keep raw prompts, reasoning, secrets and sensitive results out of logs.

For a controlled worker-loss test, use a disposable session with a read-only tool. Interrupt a worker during generation. Verify the application reports the failed turn and does not execute a partial call or repeat the completed action. Restore the session and rerun the probe.
