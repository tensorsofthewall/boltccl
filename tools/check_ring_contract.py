#!/usr/bin/env python3
"""BCCL-7I drift check: tests/verbs/ring_contract.txt against src/transport/verbs/ring_admission.hpp and, optionally, the driver sources.

Usage: check_ring_contract.py [--repo DIR] [--driver DIR]

Without --driver only the BoltCCL side is checked (what the ctest runs). With --driver the driver tree is searched for the attribute name and for
the validated sizes and reserve (the driver is a separate repository; the lead compares the printed driver hits by eye as well). Exit 0: no drift."""
import argparse
import pathlib
import re
import sys


def contract(path):
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            k, _, v = line.partition("=")
            out[k.strip()] = v.strip()
    return out


def header_values(text):
    def num(name):
        m = re.search(r"\b%s\s*=\s*(\d+)\s*;" % name, text)
        return m.group(1) if m else None

    def string(name):
        m = re.search(r"\b%s\s*=\s*\"([^\"]*)\"\s*;" % name, text)
        return m.group(1) if m else None

    sizes = re.search(r"kRxRingValidatedSizes\[\]\s*=\s*\{([^}]*)\}", text)
    return {
        "reserve_frames": num("kRxRingReserveFrames"),
        "frame_bytes": num("kRxRingFrameBytes"),
        "validated_sizes": ",".join(x.strip() for x in sizes.group(1).split(",")) if sizes else None,
        "attribute": string("kRxRingAttribute"),
        "sysfs_root": string("kInfinibandSysfsRoot"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=str(pathlib.Path(__file__).resolve().parent.parent))
    ap.add_argument("--driver")
    args = ap.parse_args()
    repo = pathlib.Path(args.repo)
    want = contract(repo / "tests/verbs/ring_contract.txt")
    have = header_values((repo / "src/transport/verbs/ring_admission.hpp").read_text())
    bad = 0
    for k, v in have.items():
        if want.get(k) != v:
            print("DRIFT %s: contract=%r header=%r" % (k, want.get(k), v))
            bad += 1
    r = int(want["reserve_frames"])
    if 4 * 32 + r + 1 != int(want["required_16k_w32"]):
        print("DRIFT required_16k_w32 is not 4 * 32 + R + 1")
        bad += 1
    if str(160) not in want["validated_sizes"].split(","):
        print("DRIFT the validated sizes do not contain the 16 KiB size")
        bad += 1
    if args.driver:
        drv = pathlib.Path(args.driver)
        files = [p for p in drv.rglob("*") if p.suffix in (".c", ".h", ".md", ".txt", ".sh") and ".git" not in p.parts]
        hits = {"attribute": [], "reserve": [], "sizes": []}
        for p in files:
            t = p.read_text(errors="replace")
            if want["attribute"] in t:
                hits["attribute"].append(str(p))
            if re.search(r"\b(reserve|RESERVE)\b[^\n]*\b%s\b" % want["reserve_frames"], t):
                hits["reserve"].append(str(p))
            if all(re.search(r"\b%s\b" % s, t) for s in want["validated_sizes"].split(",")) and re.search(r"rx_ring|RXN", t):
                hits["sizes"].append(str(p))
        for k, v in hits.items():
            print("driver %s: %s" % (k, ", ".join(v) if v else "NOT FOUND"))
        if not hits["attribute"]:
            print("DRIFT the driver does not mention the attribute %s" % want["attribute"])
            bad += 1
    print("ring contract: %s" % ("OK" if bad == 0 else "%d drift(s)" % bad))
    return 1 if bad else 0


sys.exit(main())
