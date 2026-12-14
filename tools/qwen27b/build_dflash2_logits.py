#!/usr/bin/env python3
"""Build the diagnostic with the flags and archives of a trusted Gufo Ninja build."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="configured release directory containing gufo")
    build = parser.parse_args().build.resolve()
    source = Path(__file__).resolve().with_name("dflash2_logits.cpp")
    output = build / "dflash2_logits"
    commands = json.loads((build / "compile_commands.json").read_text())
    item, = [x for x in commands if x["file"].endswith("/qwen/hip/batched_decode.cpp")]
    compile_cmd = shlex.split(item["command"])
    obj = output.with_suffix(".o")
    compile_cmd[compile_cmd.index(item["file"])] = str(source)
    compile_cmd[compile_cmd.index("-o") + 1] = str(obj)
    subprocess.run(compile_cmd, cwd=build, check=True)
    lines = subprocess.check_output(["ninja", "-t", "commands", "gufo"], cwd=build, text=True)
    link = shlex.split(lines.splitlines()[-1])
    if link[:2] != [":", "&&"] or link[-2:] != ["&&", ":"] or "-Xlinker" not in link:
        raise RuntimeError("Unrecognized link command. Use the Linux release preset with Ninja.")
    libraries = link[link.index("-o") + 2:-2]
    if not any(x.endswith("libgufo_qwen_kernels.a") for x in libraries):
        raise RuntimeError("The build must include the Qwen extension")
    cmd = link[2:link.index("-Xlinker")] + [str(obj), "-o", str(output), "-Wl,--start-group"]
    subprocess.run(cmd + libraries + ["-Wl,--end-group"], cwd=build, check=True)
    print(output)


if __name__ == "__main__":
    main()
