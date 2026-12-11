"""Build a scene's Gazebo world from a config: run the mesh2sdf steps in order, then check the worlds.

Each step runs as its own process (python -m gs2sdf.mesh2sdf.<step>) and its command is printed,
so any step can be rerun by hand. A step block's keys are that script's --options, with
underscores for dashes. Relative paths are relative to the current directory.

After assemble_world, every world written is checked: `gz sdf -k`, then a short headless
`gz sim -s` load (without the gs_sensors plugin block, whose splat loading is Step 6).

Every step and world load runs in a memory-capped scope (systemd-run --user), so running out
of memory kills only that process, never another program on the machine. The cap defaults to
the memory available at start minus a margin; --memory-limit sets it.
"""

import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

STEPS = ("fit_ground_frame", "decimate_mesh", "export_collision_mesh", "export_visual_mesh", "assemble_world")
CHECK_ITERATIONS = 1000
CHECK_TIMEOUT_S = 600
MEMORY_MARGIN_GB = 2.0
KILLED = (137, -9)


def add_arguments(parser):
    parser.add_argument("config", type=Path)
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--from", dest="start", choices=STEPS, help="start at this step")
    which.add_argument("--only", choices=STEPS, help="run only this step")
    parser.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    parser.add_argument("--inspect", action="store_true",
                        help="also write the slow inspection artifacts (decimate_mesh's self-intersection report)")
    parser.add_argument("--memory-limit", type=float, metavar="GB",
                        help=f"memory cap per step (default: available memory at start minus {MEMORY_MARGIN_GB:g} GB)")


def available_memory_gb():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1e6
    return None


def memory_cap(limit_gb, dry_run):
    """(command prefix running a process in a memory-capped systemd scope, its description); [] if unavailable."""
    if limit_gb is None:
        available = available_memory_gb()
        if available is None:
            print("warning: no MemAvailable in /proc/meminfo; steps run without a memory cap")
            return [], "no cap"
        limit_gb = available - MEMORY_MARGIN_GB
    if limit_gb <= 0:
        sys.exit(f"memory limit {limit_gb:.1f} GB: not enough free memory to run")
    prefix = ["systemd-run", "--user", "--scope", "--quiet",
              "-p", f"MemoryMax={int(limit_gb * 1e9)}", "-p", "MemorySwapMax=0"]
    if not dry_run and (shutil.which("systemd-run") is None
                        or subprocess.run([*prefix, "true"], capture_output=True).returncode != 0):
        print("warning: systemd-run --user --scope is unavailable; steps run without a memory cap")
        return [], "no cap"
    print(f"memory cap per step: {limit_gb:.1f} GB")
    return prefix, f"{limit_gb:.1f} GB"


def path(value):
    return Path(os.path.expanduser(str(value))).absolute()


def flags(options):
    out = []
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if value is True:
            out.append(flag)
        elif value is False or value is None:
            continue
        elif isinstance(value, list):
            for item in value:
                out += [flag, str(item)]
        else:
            out += [flag, str(value)]
    return out


def step_commands(config):
    inputs = config["inputs"]
    ground, noground, splat = path(inputs["ground_mesh"]), path(inputs["noground_mesh"]), path(inputs["splat"])
    out = path(config["output_dir"])
    transform = out / "gs_frame_transform.json"
    options = {step: dict(config.get(step) or {}) for step in STEPS}

    commands = {
        "fit_ground_frame": [[ground, noground, out, *flags(options["fit_ground_frame"])]],
        "decimate_mesh": [[noground, out, *flags(options["decimate_mesh"])]],
        "export_collision_mesh": [[out / "decimated_mesh.ply", transform, out,
                                   *flags(options["export_collision_mesh"])]],
        "export_visual_mesh": [[ground, noground, transform, out, *flags(options["export_visual_mesh"])]],
        "assemble_world": [],
    }
    for name, world in (options["assemble_world"] or {"world.sdf": {}}).items():
        world = dict(world or {})
        extra = []
        if world.pop("visual_mesh", False):
            extra += ["--visual-mesh", out / "visual_mesh.obj"]
        if world.pop("ground_split", False):
            extra += ["--ground-mesh", ground, "--noground-mesh", noground]
        commands["assemble_world"].append([out / "collision_mesh.obj", out / "ground_plane.json", transform, splat,
                                           out, "--output-name", name, *extra, *flags(world)])
    return out, commands


def check_world(world, dry_run, cap, limit_text):
    gz_check = ["gz", "sdf", "-k", str(world)]
    print("$ " + shlex.join(gz_check), flush=True)
    copy = world.with_name(f".check_{world.name}")
    print(f"$ gz sim -s -r --headless-rendering --iterations {CHECK_ITERATIONS} {copy}  "
          f"(copy without the gs_sensors plugin)", flush=True)
    if dry_run:
        return True
    if subprocess.run(gz_check).returncode != 0:
        return False

    sdf = re.sub(r'\s*<plugin filename="gs_sensors_gz".*?</plugin>', "", world.read_text(), flags=re.S)
    copy.write_text(sdf)
    env = dict(os.environ, GZ_PARTITION=f"gs2sdf_check_{os.getpid()}")
    env.setdefault("GZ_IP", "127.0.0.1")
    try:
        result = subprocess.run([*cap, "gz", "sim", "-s", "-r", "--headless-rendering", "--iterations",
                                 str(CHECK_ITERATIONS), "-v", "2", str(copy)],
                                env=env, capture_output=True, text=True, timeout=CHECK_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        print(f"FAIL {world.name}: gz sim did not finish {CHECK_ITERATIONS} iterations in {CHECK_TIMEOUT_S} s")
        return False
    finally:
        copy.unlink(missing_ok=True)
    if result.returncode in KILLED:
        print(f"FAIL {world.name}: gz sim was killed, most likely by the memory cap ({limit_text})")
        return False
    errors = [line for line in (result.stdout + result.stderr).splitlines() if "[Err]" in line]
    for line in errors:
        print(line)
    ok = result.returncode == 0 and not errors
    print(f"{'ok' if ok else 'FAIL'} {world.name}: gz sim exit {result.returncode}, {len(errors)} error lines")
    return ok


def run(args):
    config = yaml.safe_load(args.config.read_text())
    unknown = set(config) - {"output_dir", "inputs", *STEPS}
    if unknown:
        sys.exit(f"{args.config}: unknown keys {sorted(unknown)}")
    out, commands = step_commands(config)
    if not args.inspect:
        commands["decimate_mesh"][0].append("--no-self-intersection-check")
    cap, limit_text = memory_cap(args.memory_limit, args.dry_run)

    if args.only:
        steps = [args.only]
    else:
        steps = list(STEPS[STEPS.index(args.start):] if args.start else STEPS)

    for step in steps:
        print(f"\n== {step}", flush=True)
        for command in commands[step]:
            command = [sys.executable, "-m", f"gs2sdf.mesh2sdf.{step}", *map(str, command)]
            print("$ " + shlex.join(command), flush=True)
            if args.dry_run:
                continue
            code = subprocess.run([*cap, *command]).returncode
            if code in KILLED:
                print(f"\n{step} was killed, most likely by the memory cap ({limit_text}); stopping.")
                return 1
            if code != 0:
                print(f"\n{step} failed; stopping.")
                return 1

    if "assemble_world" not in steps:
        return 0
    print("\n== check worlds", flush=True)
    worlds = [out / command[command.index("--output-name") + 1] for command in commands["assemble_world"]]
    results = [check_world(world, args.dry_run, cap, limit_text) for world in worlds]
    return 0 if all(results) else 1
