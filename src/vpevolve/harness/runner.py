"""Execute a real Pi session with a JSON-lines bridge to domain tools."""

import json
import os
import selectors
import signal
import subprocess
import time
from importlib.resources import files
from pathlib import Path

from ..environment.kernels.common import once, write
from ..paths import location
from .context import check_payload


class SessionCallLimit(RuntimeError):
    """A configured role call bound stopped before another API reservation."""


class PiHarness:
    def __init__(self, budget, models, root):
        self.budget, self.models, self.root = budget, models, Path(root)

    def run(self, role, invocation, prompt, system, tools, dispatch):
        model = dict(self.models[role])
        # The curator submits an object, not a string containing a second JSON
        # document. Apply the same provider schema enforcement to the normal
        # three-role loop and direct mode. An explicit [] remains a capability
        # opt-out for providers that cannot enforce tool schemas; record the
        # effective configuration in request.json either way.
        if role == "curator" and any(t["name"] == "update_experience" for t in tools):
            model.setdefault("strict_tools", ["update_experience"])
        if model.get("thinking", "off") != "off":
            raise ValueError("This adapter currently supports thinking=off only")
        strict = model.get("strict_tools", [])
        if (
            not isinstance(strict, list)
            or not all(isinstance(name, str) for name in strict)
            or len(set(strict)) != len(strict)
            or set(strict) - {tool["name"] for tool in tools}
        ):
            raise ValueError("strict_tools must name distinct available tools")
        extra = model.get("extra_body", {})
        if not isinstance(extra, dict) or set(extra) - {
            "thinking",
            "chat_template_kwargs",
            "reasoning_effort",
        }:
            raise ValueError(
                "Unsupported provider options; cannot override messages, tools or model"
            )
        if "thinking" in extra and extra["thinking"] != {"type": "disabled"}:
            raise ValueError(
                "Provider thinking configuration conflicts with thinking=off"
            )
        for key in ("model", "base_url", "context_window", "max_tokens"):
            if key not in model:
                raise ValueError("Missing model configuration: " + key)
        if model.get("api_key_env") and not os.environ.get(model["api_key_env"]):
            raise ValueError(
                "Missing credential environment variable: " + model["api_key_env"]
            )
        directory = self.root / invocation / role
        directory.mkdir(parents=True, exist_ok=True)
        config = {
            "model": model,
            "directory": str(directory),
            "piRuntime": str(location("envs") / "pi-runtime"),
            "prompt": prompt,
            "system": system,
            "tools": tools,
            "stopAfterTools": {
                "actor": ["run_trial", "evaluate_proposal"],
                "curator": ["update_experience"],
            }.get(role, []),
        }
        once(directory / "request.json", config)
        if (directory / "response.json").exists():
            return json.loads((directory / "response.json").read_text())["text"]
        if (directory / "intent.json").exists():
            raise RuntimeError(
                "Ambiguous interrupted model session; inspect before retrying"
            )
        once(directory / "intent.json", {"role": role, "invocation": invocation})
        env = dict(
            os.environ, PI_OFFLINE="1", PI_CODING_AGENT_DIR=str(directory / "pi-config")
        )
        host = files("vpevolve.harness").joinpath("pi/host.ts")
        outstanding = set()
        with (directory / "stderr.log").open("w") as err:
            process = subprocess.Popen(
                ["node", str(host)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                bufsize=1,
                env=env,
                cwd=directory,
                start_new_session=True,
            )
            assert process.stdin and process.stdout
            process.stdin.write(json.dumps(config) + "\n")
            process.stdin.flush()
            deadline = time.monotonic() + model.get("session_timeout_s", 1800)
            selector = selectors.DefaultSelector()
            selector.register(process.stdout, selectors.EVENT_READ)
            # Use unbuffered os.read: select + TextIO.readline can lose already-buffered lines.
            buffer = b""
            result = None
            try:
                while time.monotonic() < deadline:
                    events = selector.select(
                        min(1, max(0, deadline - time.monotonic()))
                    )
                    if not events:
                        if process.poll() is not None:
                            break
                        continue
                    chunk = os.read(process.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        message = json.loads(line)
                        kind, data = message["kind"], message.get("data", {})
                        if kind == "fatal":
                            if "session_call_limit_reached" in message["error"]:
                                once(directory / "failure.json", message)
                                raise SessionCallLimit(message["error"])
                            raise RuntimeError(message["error"])
                        if kind == "done":
                            result = message
                            break
                        reply = {"id": message["id"]}
                        try:
                            if kind == "model_start":
                                key = f"{invocation}/{role}/{message['id']}"
                                self.budget.reserve(key, "model_calls", data)
                                outstanding.add(key)
                                once(
                                    directory / f"call-{message['id']}-request.json",
                                    data,
                                )
                                reply["result"] = key
                            elif kind == "model_payload":
                                if data["call"] not in outstanding:
                                    raise ValueError(
                                        "Payload without an active model reservation"
                                    )
                                call_id = data["call"].rsplit("/", 1)[-1]
                                once(
                                    directory / f"call-{call_id}-payload.json",
                                    data["payload"],
                                )
                                check = check_payload(model, data["payload"])
                                if check is not None:
                                    once(
                                        directory / f"call-{call_id}-context.json",
                                        check,
                                    )
                                    if not check["fits"]:
                                        # Pi recognizes this as overflow and uses
                                        # its native one-time compact-and-retry.
                                        raise ValueError(
                                            "maximum context length exceeded before generation: "
                                            + json.dumps(check)
                                        )
                                reply["result"] = {"recorded": True}
                            elif kind == "compaction_event":
                                once(
                                    directory / f"compaction-{message['id']}.json", data
                                )
                                reply["result"] = {"recorded": True}
                            elif kind == "model_end":
                                key = data["call"]
                                self.budget.finish(
                                    key,
                                    data["message"],
                                    "failed"
                                    if data["message"].get("stopReason") == "error"
                                    else "complete",
                                )
                                outstanding.discard(key)
                                reply["result"] = {"recorded": True}
                            elif kind == "tool":
                                once(
                                    directory / f"tool-{message['id']}-request.json",
                                    data,
                                )
                                reply["result"] = dispatch(
                                    data["name"], data["arguments"]
                                )
                                once(
                                    directory / f"tool-{message['id']}-result.json",
                                    reply["result"],
                                )
                            else:
                                raise ValueError("Unknown bridge message: " + kind)
                        except Exception as exc:  # noqa: BLE001 -- serialize tool/provider failures across the bridge
                            reply["error"] = str(exc) or type(exc).__name__
                            once(
                                directory / f"bridge-{message['id']}-error.json",
                                {"kind": kind, "error": reply["error"]},
                            )
                        process.stdin.write(json.dumps(reply, allow_nan=False) + "\n")
                        process.stdin.flush()
                    if result is not None:
                        break
                if result is None:
                    raise RuntimeError(
                        "Pi session failed or timed out; inspect stderr.log"
                    )
                process.wait(timeout=10)
                if result.get("stopReason") == "error" or result.get("error"):
                    if "session_call_limit_reached" in str(result.get("error")):
                        once(directory / "failure.json", result)
                        raise SessionCallLimit(result["error"])
                    raise RuntimeError(result.get("error") or "Model returned an error")
                if result.get("stopReason") in {"length", "aborted"}:
                    raise RuntimeError(
                        "Incomplete model response: " + result["stopReason"]
                    )
                write(directory / "response.json", result)
                return result["text"]
            finally:
                selector.close()
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                process.stdin.close()
                process.stdout.close()
                for key in outstanding:
                    self.budget.finish(
                        key,
                        {"error": "session_interrupted", "usage": "unknown"},
                        "failed",
                    )
