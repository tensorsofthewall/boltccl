#!/usr/bin/env python3
"""Two probe processes over TCP loopback: the default point records carry no verify field and the opt-in records differ from them by exactly the four verify fields.

Usage: probe_verify_e2e.py <communicator_probe>"""
import json
import os
import socket
import subprocess
import sys

VERIFY = {"verify_all", "verified_msgs", "verified_bytes", "verify_mismatch"}
OPS = "stream01,stream10,streambi"


def free_ports():
    s = [socket.socket() for _ in range(2)]
    for x in s:
        x.bind(("127.0.0.1", 0))
    ports = [x.getsockname()[1] for x in s]
    for x in s:
        x.close()
    return ports


def run(probe, verify):
    ports = free_ports()
    peers = ",".join("127.0.0.1:%d" % p for p in ports)
    env = dict(os.environ)
    env.pop("BOLTCCL_BENCH_VERIFY_ALL", None)
    if verify is not None:
        env["BOLTCCL_BENCH_VERIFY_ALL"] = verify
    procs = [
        subprocess.Popen([probe, "--rank", str(r), "--peers", peers, "--ops", OPS, "--sizes", "4096,65536", "--iters", "10", "--budget-mib", "4", "--label", "e2e"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, text=True) for r in (0, 1)]
    out = [p.communicate(timeout=300) for p in procs]
    recs = []
    for r, p in enumerate(procs):
        if p.returncode != 0:
            sys.exit("rank %d exited %d: %s" % (r, p.returncode, out[r][1][-400:]))
        recs.append([json.loads(l) for l in out[r][0].splitlines() if l.startswith("{") and json.loads(l)["op"] in OPS.split(",")])
    return recs


def main():
    probe = sys.argv[1]
    off = run(probe, None)
    on = run(probe, "1")
    for rank in (0, 1):
        assert len(off[rank]) == len(on[rank]) == 6, (len(off[rank]), len(on[rank]))
        for a, b in zip(off[rank], on[rank]):
            assert not (set(a) & VERIFY), "default record has verify fields: %s" % sorted(set(a) & VERIFY)
            assert set(b) - set(a) == VERIFY and set(a) <= set(b), (a["op"], sorted(set(b) ^ set(a)))
            assert b["verify_all"] == 1 and b["verify_mismatch"] == 0
    # The receiving rank of each one-way stream, and both ranks of the duplex stream, verified messages.
    for rank, op in ((1, "stream01"), (0, "stream10"), (0, "streambi"), (1, "streambi")):
        for rec in on[rank]:
            if rec["op"] == op:
                assert rec["verified_msgs"] > 0 and rec["verified_bytes"] == rec["verified_msgs"] * rec["bytes"], rec
    # An explicit 0 is off.
    zero = run(probe, "0")
    assert all(not (set(r) & VERIFY) for rank in zero for r in rank)
    print("probe verify e2e: OK")


main()
