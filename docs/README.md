# ChatOpenGP documentation

Start with the [installation and quick start](../README.md) if you already have a running head. Otherwise follow [deployment](deployment.md) first.

| Guide | What you will find |
| --- | --- |
| [Architecture and HTTP protocol](architecture.md) | Ownership of inference, tool execution and history, with a request trace |
| [Deployment](deployment.md) | Coordinator setup, one-node TCP and multi-node libp2p sessions |
| [Python API](api.md) | Model settings, message types, tool binding, streaming and exceptions |
| [Tool calling and LangGraph](agents.md) | Direct use, graph routing, execution policy and custom tools |
| [Testing](testing.md) | Offline, C++ and live checks, verification status and release checklist |
| [Troubleshooting](troubleshooting.md) | Symptoms, likely causes and recovery |
| [Original implementation plan](implementation_plan.md) | Branch comparisons, design choices and proposed future work |
| [Technical design PDF](../OpenGP_Agentic_AI_and_Tool_Calling_Technical_Design.pdf) | Original model protocols and agent runtime proposal |

The operational guides describe `langchain-opengp` 0.1.0 with the `opengp_dis_libp2p` executor at `cfedfeb`. The plan records earlier revisions and options that were considered.
