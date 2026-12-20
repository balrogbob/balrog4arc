import argparse

from . import load, monthly, render


def main(argv=None):
    p = argparse.ArgumentParser(prog="ledger")
    p.add_argument("file")
    a = p.parse_args(argv)
    print(render(monthly(load(a.file))))


if __name__ == "__main__":
    main()
