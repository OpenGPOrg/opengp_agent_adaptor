# Troubleshooting ChatOpenGP

[Documentation](README.md) · [Deployment](deployment.md) · [Testing](testing.md)

## Start with the head

Run these checks from the application machine with the environment variables from the [quick start](../README.md).

```sh
curl -fsS "${OPENGP_BASE_URL%/v1}/health"
curl -fsS "$OPENGP_BASE_URL/models"
python scripts/probe.py
```

The first two requests check reachability and model identity. The probe performs real inference and executes one local, read-only demonstration function if requested.

| Symptom | What to check |
| --- | --- |
| Connection refused or HTTP 404 | Use the head’s HTTP port, usually 8080. The coordinator uses WebSockets, usually on 8765. Include `/v1` once in the base URL. |
| Head waits for workers | Check the coordinator address, model filenames, node eligibility, transport and requested minimum node count. |
| Native mode fails the health check | Start `opengp_executor --role server`. The standalone `opengp_server` lacks native tools at the inspected revision. |
| Health succeeds but the model answers directly | Confirm the executor revision and template. Repeat the stock probe. Automatic tool selection allows a direct answer, so one missed call is inconclusive. |
| Probe reports an unexpected request | Inspect the requested function and argument types without executing it. The probe expects exactly `get_stock_count(product="apples")`. |
| Probe cannot reproduce the count | Verify the assistant request and matching tool result are both replayed. Check template support and remaining context. |
| `ValueError` when binding tools | Enable native mode, use unique function names and remove unsupported forced choices or strict schema flags. |
| `ProtocolError` during replay | Inspect the order of messages and IDs. After a session restart, start a new conversation if IDs collide. Preserve prior execution records. |
| `ContextError` | Check `effective_ctx`. Reduce schema size and output, trim complete older turns or restart with a larger supported context. |
| `InferenceError` with `length` | Check both the completion budget and remaining context. Discard partial calls. |
| `network_error` or failed prefill | Check worker and head logs for the session. Confirm links and layer assignments before retrying inference. |
| SSE closes early or stalls | Check proxy buffering, keepalive handling and HTTP timeouts. Compare a non-streaming call. Never execute an unfinished call. |
| Graph reaches a budget or validation error | Inspect the last completed turn. A strict schema rejects stringified integers and extra fields. A tool requires another model turn to consume its result. |

For a bug report, include the adapter version, engine commit, model ID, session context, topology, error class and finish reason. Redact tokens, prompts, private tool arguments and results. Before retrying any operation with side effects, consult the application’s stored outcome.
