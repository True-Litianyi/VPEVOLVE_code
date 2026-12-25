from importlib.resources import files


def process_manual():
    return files("vpevolve").joinpath("process_manual.md").read_text(encoding="utf-8")
