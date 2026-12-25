import json, re, subprocess, shutil, os, signal
from pathlib import Path
from .kernels.common import write, once, reference, verify_ref, require
from .kernels.common import digest
from .kernels.recipe_validation import ALLOWED


def _opc_constraint(directory):
    for stream in ("stdout", "stderr"):
        path = directory / f"opc.{stream}.log"
        try:
            with path.open(errors="replace") as lines:
                for line in lines:
                    if not line.strip().startswith("ERROR: inside options block "):
                        continue
                    match = re.fullmatch(
                        r'"(\w+)" must be (larger|smaller) than "(\w+)"\.',
                        next(lines, "").strip(),
                    )
                    if match:
                        left, relation, right = match.groups()
                        if left in ALLOWED and right in ALLOWED:
                            return f"{left} must be {relation} than {right}"
        except OSError:
            continue
    return None


def execute(argv, directory, stem, timeout=14400):
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    intent = directory / (stem + "-intent.json")
    result = directory / (stem + "-result.json")
    require(
        isinstance(argv, list) and argv and all(isinstance(x, str) for x in argv),
        "command_argv_required",
    )
    if result.exists():
        require(
            json.loads(intent.read_text()) == {"argv": argv}, "existing_command_changed"
        )
        data = json.loads(result.read_text())
        require(data["returncode"] == 0, "previous_command_failed")
        return data
    require(not intent.exists(), "ambiguous_command_no_resubmit")
    once(intent, {"argv": argv})
    with (
        (directory / (stem + ".stdout.log")).open("w") as out,
        (directory / (stem + ".stderr.log")).open("w") as err,
    ):
        p = subprocess.Popen(
            argv, cwd=directory, stdout=out, stderr=err, start_new_session=True
        )
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            write(
                result,
                {"returncode": p.returncode, "status": "timeout", "timeout_s": timeout},
            )
            raise
    value = {"returncode": p.returncode}
    write(result, value)
    if p.returncode:
        detail = _opc_constraint(directory) if stem == "opc" else None
        message = "native_command_failed:" + stem
        raise RuntimeError(f"{message}:{detail}" if detail else message)
    return value


def execution_comments(deck):
    from .kernels import spatial_rules

    first, separator, body = deck.partition("\n")
    if len(first) <= 32767 or not first.startswith(spatial_rules.PREFIX):
        return deck
    spatial_rules.strip(deck)
    payload = first[3:]
    wrapped = "\n".join(
        "// " + payload[i : i + 4000] for i in range(0, len(payload), 4000)
    )
    return wrapped + separator + body


def materialize(deck, target, output):
    import klayout.db as k

    l = k.Layout()
    l.read(str(target))
    top = l.top_cell().name
    require(
        all('"' not in str(p) and "\n" not in str(p) for p in (target, output)),
        "unsafe_path",
    )
    fields = [
        (r"^LAYOUT PATH [^\n]*$", f'LAYOUT PATH "{target}"'),
        (r"^LAYOUT PRIMARY [^\n]*$", f'LAYOUT PRIMARY "{top}"'),
        (r"^DRC RESULTS DATABASE [^\n]*$", f'DRC RESULTS DATABASE "{output}" GDSII'),
    ]
    transport_base = execution_comments(deck)
    child = transport_base
    for pattern, replacement in fields:
        child, n = re.subn(pattern, lambda m: replacement, child, flags=re.M)
        require(n == 1, "one_transport_line_required:" + pattern)
    fixed = lambda text: re.sub(
        "|".join(x[0] for x in fields), "TRANSPORT", text, flags=re.M
    )
    require(fixed(child) == fixed(transport_base), "nontransport_edit")
    return child


def native_job(root, name, deck, layout, argv):
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    body = (
        Path(deck)
        .read_text()
        .replace("{input_oas_path}", str(Path(layout).resolve()))
        .replace("{output_oas_path}", str(folder / "results.gds"))
    )
    require("LITHO" not in body.upper(), "native_pattern_job_cannot_run_OPC")
    path = folder / "runtime.svrf"
    path.write_text(body)
    execute(argv + [str(path)], folder, "native", 600)
    require((folder / "results.gds").exists(), "native_output_missing")
    return folder


def build_pattern(root, contract, hotspot, scope):
    from .kernels.pattern_geometry import prepare_geometry, region, header

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    refs = contract["input_refs"]
    target = refs["target"]
    verify_ref(target)
    layer = contract["target_layer"]
    tools = contract["tools"]
    prepare_geometry(root, target, layer, hotspot, scope)
    g = json.loads((root / "geometry.json").read_text())
    stem = g["stem"]
    capture = native_job(
        root,
        "capture",
        root / "capture.svrf",
        root / "capture-input.gds",
        tools["native_argv"],
    )
    library = root / (stem + ".pmdb")
    macro = root / (stem + ".svrf")
    shutil.copyfile(capture / library.name, library)
    execute(
        [
            tools["pdl_binary"],
            "compile",
            "input",
            str(library),
            "output",
            str(macro),
            "gen_count_layer",
            "gen_pat_names",
        ],
        root,
        "pdl",
        180,
    )
    match = re.search(r"^DMACRO\s+(\S+)\s+([^{}]+)\{", macro.read_text(), re.M)
    require(
        match is not None
        and match[2].split()
        == ["in_target", "options_string", "out_Marker", "out_match_count"],
        "native_signature_changed",
    )
    text = (
        header(layer)
        + 'INCLUDE "'
        + str(macro)
        + '"\nCMACRO '
        + match[1]
        + ' target " " repair_matches count_matches\nrepair_check { COPY repair_matches }\ncount_check { COPY count_matches }\nDRC CHECK MAP repair_check 901 0\nDRC CHECK MAP count_check 902 0\n'
    )
    (root / "match.svrf").write_text(text)
    native_job(
        root,
        "match",
        root / "match.svrf",
        root / "source-and-fixtures.gds",
        tools["native_argv"],
    )
    got = region(root / "match/results.gds", 901)
    boxes = {
        (p.bbox().left, p.bbox().bottom, p.bbox().right, p.bbox().top)
        for p in got.each()
    }
    checks = [
        {
            **f,
            "matching_focus_marker": tuple(f["focus_bbox_dbu"]) in boxes,
            "pass": (tuple(f["focus_bbox_dbu"]) in boxes) == f["positive"],
        }
        for f in g["fixtures"]
    ]
    fixture = {
        "pass": all(f["pass"] for f in checks),
        "checks": checks,
        "scope": "Native matching; does not prove lithographic transfer.",
    }
    source = {
        "pass": tuple(g["focus_bbox_dbu"]) in boxes,
        "source_layout_ref": target,
        "source_focus_bbox_dbu": g["focus_bbox_dbu"],
    }
    require(fixture["pass"] and source["pass"], "native_pattern_validation_failed")
    write(root / "fixture-audit.json", fixture)
    write(root / "source-audit.json", source)
    asset = {
        "schema": "validated-native-pattern/v1",
        "validated": True,
        "macro_name": match[1],
        "arguments": match[2].split(),
        "macro_ref": reference(macro),
        "library_ref": reference(library),
        "remote_macro_path": str(macro),
        "fixture_audit": fixture,
        "source_match_audit": source,
        "marker_scope": scope,
        "target_edge_id": hotspot["edge_id"],
        "evidence_refs": [
            reference(root / p)
            for p in (
                "geometry.json",
                "fixture-audit.json",
                "source-audit.json",
                "capture/native-result.json",
                "match/native-result.json",
                "match/results.gds",
            )
        ],
    }
    write(root / "asset.json", asset)
    return reference(root / "asset.json")


def backend(request_path, response_path):
    from .resources import slot
    from ..paths import location

    request = json.loads(Path(request_path).read_text())
    contract = request["contract"]
    allowed = {
        "CALIBRE_HOME",
        "MGC_HOME",
        "USE_CALIBRE_VCO",
        "MGLS_LICENSE_FILE",
        "LM_LICENSE_FILE",
        "TMPDIR",
    }
    environment = contract.get("environment", {})
    if set(environment) - allowed:
        raise ValueError("unsupported_backend_environment")
    previous = {key: os.environ.get(key) for key in environment}
    try:
        os.environ.update(environment)
        pool = contract.get("resource_pool") or str(location("cache") / "calibre-slots")
        with slot(
            pool,
            contract.get("max_concurrent_jobs", 1),
            contract.get("capacity_timeout", 300),
        ):
            return _backend(request_path, response_path)
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _backend(request_path, response_path):
    from .measurement import measure

    request = json.loads(Path(request_path).read_text())
    c = request["contract"]
    root = Path(response_path).resolve().parent
    require(c.get("mode") == "physical", "physical_contract_required")
    for ref in c["input_refs"].values():
        verify_ref(ref)
    answer = {"request_sha256": digest(request)}
    if request["operation"] == "build_pattern":
        identity = digest(
            {
                "layout": c["input_refs"]["target"]["sha256"],
                "hotspot": request["hotspot"],
                "scope": request["marker_scope"],
            }
        )[:16]
        answer["asset_ref"] = build_pattern(
            root / identity, c, request["hotspot"], request["marker_scope"]
        )
    elif request["operation"] == "evaluate":
        recipe = verify_ref(
            {"path": request["recipe_path"], "sha256": request["recipe_sha256"]}
        )
        target = verify_ref(c["input_refs"]["target"])
        gauges = verify_ref(c["input_refs"]["gauges"])
        runtime = root / "runtime.svrf"
        runtime.write_text(
            materialize(recipe.read_text(), target, root / "calibre_results.gds")
        )
        execute(
            c["tools"]["opc_argv"] + [str(runtime)],
            root,
            "opc",
            c.get("timeout", 14400),
        )
        proof = {
            "raw_root": str(root),
            "execution_ok": True,
            "returncode": 0,
            "process_refs": {
                "runtime_recipe": reference(runtime),
                "result": reference(root / "opc-result.json"),
            },
            "three_deck_proof": {
                "only_three_transport_lines_changed": True,
                "comparison_base": "recipe_with_validated_provenance_comment_wrapping",
                "source_recipe": reference(recipe),
                "provenance_comment_wrapped": execution_comments(recipe.read_text())
                != recipe.read_text(),
                "executable_bytes_unchanged_by_comment_wrapping": True,
                "runtime_sha256": reference(runtime)["sha256"],
            },
        }
        write(root / "process-proof.json", proof)
        answer.update(
            measure(root, target, gauges, root / "measurement", c["mrc_profile_nm"])
        )
        answer.update(
            recipe_sha256=request["recipe_sha256"],
            movement_log_ref=reference(root / "opc.stdout.log"),
        )
    else:
        raise ValueError("unknown_backend_operation")
    write(response_path, answer)
