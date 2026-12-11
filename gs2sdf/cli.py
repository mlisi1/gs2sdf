import argparse

from gs2sdf import build_world


def main():
    parser = argparse.ArgumentParser(prog="gs2sdf")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help=build_world.__doc__.splitlines()[0],
                                description=build_world.__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    build_world.add_arguments(build)
    args = parser.parse_args()
    raise SystemExit(build_world.run(args))


if __name__ == "__main__":
    main()
