# Running OpenGP for agent applications

[Documentation](README.md) · [Troubleshooting](troubleshooting.md)

Use `opengp_executor --role server` from `opengp_dis_libp2p` for both topologies. The coordinator assigns layers and the head exposes the HTTP API. A one-node session still uses a coordinator. With a remote worker, the adapter continues to send each request to the head.

| Component | Where it runs | What it needs |
| --- | --- | --- |
| Coordinator | One reachable host | WebSocket endpoint accessible to participating executors |
| Head | Machine serving HTTP | Model file, coordinator address and enough context for messages, tools and output |
| Worker | Each additional machine | Same GGUF, compatible executor build and peer connectivity |
| Python application | Head or trusted client | HTTP access to the head and credentials for its own tools |

## Prepare the engine

Skip this section if you already have an executor build. Run these commands in the engine checkout, using a separate Python environment for the coordinator. For libp2p, install Go and enable the bridge when building the executor on each machine.

```sh
cd ../opengp_dis_libp2p
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DOPENGP_LIBP2P=ON
cmake --build build --target opengp_executor -j 2
python -m pip install -r coordinator/requirements.txt
```

For local TCP alone, use `-DOPENGP_LIBP2P=OFF`. No engine source changes are required. On the head, set `OPENGP_MODEL` to the GGUF filename, for example `export OPENGP_MODEL=qwen2.5-1.5b-instruct-q4_k_m.gguf`. Use the same ID in the application.

## Single node

If a head is already running, skip this section. These commands assume an existing executor build and a coordinator environment with the engine's Python requirements. Set `OPENGP_MODEL` in each relevant shell. From `opengp_dis_libp2p/` start a coordinator in its own terminal.

```sh
python coordinator/coordinator.py --host 127.0.0.1 --port 8765
```

For one node, use a coordinator with no other eligible workers. Point the head at the folder containing the GGUF. The example uses the adjacent workspace model directory.

```sh
./build/opengp_executor --role server --coordinator ws://127.0.0.1:8765 \
  --transport ipv4_tcp --advertise-host 127.0.0.1 --models-dir ../OpenGP_DIS/models \
  --model "$OPENGP_MODEL" --min-nodes 1 --ctx-size 4096 --host 127.0.0.1 --port 8080
```

## Multiple nodes

For multiple nodes, use your reachable coordinator and configured libp2p transport. The loopback coordinator in the previous example accepts only local connections. Bind the coordinator to a reachable private interface and set `coordinator.ws_url` on every node. Start workers before the head. The head and workers must have the same GGUF. Use a configuration file with your own coordinator, model directory and transport settings.

```sh
# Each worker
./build/opengp_executor --config "$OPENGP_CONFIG" --role worker
# Head
./build/opengp_executor --config "$OPENGP_CONFIG" --role server \
  --model "$OPENGP_MODEL" --min-nodes 2 --ctx-size 4096 --host 127.0.0.1 --port 8080
```

`--min-nodes` is a lower bound. Confirm actual layer assignments in the coordinator logs. The HTTP listener above is local to the head. For remote applications use a protected tunnel or authenticated TLS proxy. Keep credentials and executable tools on the application side.

Set `OPENGP_CONFIG` to the path of each machine’s JSON configuration. Verify `node.models_dir`, `communicator.transport`, relay addresses and enabled IP families against your network. Avoid relying on example endpoints. Review `config/executor_config.json` in the engine checkout for the available fields.

## Check the session

Run on the head, or through the tunnel that connects the application to it.

```sh
curl -fsS http://127.0.0.1:8080/health
curl -fsS http://127.0.0.1:8080/v1/models
```

Look for `status="ok"`, `mode="distributed"`, the expected model ID and the session’s `effective_ctx`. The mode describes the serving path even when the head owns all layers. Use coordinator logs to verify the actual worker count. A model name in an HTTP request cannot switch the model loaded by the session.

Return to the adapter directory and run the [probe and live suite](testing.md). Repeat after changing the GGUF, engine build or topology.
