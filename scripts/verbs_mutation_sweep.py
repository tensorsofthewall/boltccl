#!/usr/bin/env python3
"""Mutation sweep for the VerbsLink core (BCCL-2 negative controls).

For every mutant: apply one textual change to src/transport/verbs/link.cpp, rebuild the three test executables, run them (cheapest first,
stop at the first one that fails), restore the file byte-identically, and classify the result. Detailed per-mutant logs are written under
<build-dir>/mutation-logs/<mutant>/.

Classification of a kill (taken from the FIRST failing test's log, earliest FAIL line):
  direct-invariant   a FAIL[INV] line: an invariant or functional assertion about state, values or error codes failed
  bounded-liveness   a FAIL[LIVE] line: something did not complete within its tick bound (a hang caught by a bound, not by a wall clock)
  infra-timeout      the test process hit the wall-clock limit without printing a failure
  crash              the process died on a signal or a sanitizer report (also counts as a kill, but it is not a designed detector)
  build-error        the mutant does not compile (invalid mutant, not counted)
  SURVIVED           every test passed
Usage: verbs_mutation_sweep.py --build-dir build-bccl2-rel [--only NAME ...] [--timeout 300] [--jobs 4]
The build directory must already be configured with -DBOLTCCL_BUILD_VERBS_LINK=ON. Never run it while another heavy job is running.
"""
import argparse, hashlib, json, os, re, shutil, signal, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src/transport/verbs/link.cpp")
TESTS = ["verbs_link_test", "verbs_transport_test", "verbs_link_adversarial_test"]

# (name, old text, new text). Each `old` must occur exactly once.
MUTANTS = [
    ("no-data-credit-consumption", "            ++data_sent;\n            st.max_data_in_flight", "            st.max_data_in_flight"),
    ("no-data-credit-piggyback", "h.data_ret = data_processed;", "h.data_ret = 0;"),
    ("no-control-ack-piggyback", "h.ctl_ack = ctl_processed;", "h.ctl_ack = 0;"),
    ("no-explicit-credit-message", "if ((data_processed - data_adv) >= cfg.credit_return_threshold && can_pure_ctl())", "if (false)"),
    ("no-control-send-slot-reserve", "(data_sent - data_peer_ret) < neg.peer_data_credits && free_send.size() > 1", "(data_sent - data_peer_ret) < neg.peer_data_credits"),
    ("ignore-data-credit-limit", "bool can_data() const { return (data_sent - data_peer_ret) < neg.peer_data_credits && free_send.size() > 1; }", "bool can_data() const { return free_send.size() > 1; }"),
    ("ignore-peer-window", "const std::uint64_t room = ch.peer_window - ch.sent_total;", "const std::uint64_t room = 1ull << 40;"),
    ("no-window-announcement", "if (ch.granted_total <= ch.advertised_window || ch.local_closed) continue;", "continue;"),
    ("no-sequence-check", "if (h.seq != rx_seq)\n        {", "if (false)\n        {"),
    ("no-credit-overreturn-check", "!dec_i32(data_sent, h.data_ret)", "false"),
    ("no-credit-backwards-check", "if (!dec_i32(h.data_ret, data_peer_ret) ||", "if (false ||"),
    ("no-completion-generation-check", "(sslots[slot].gen & 0xffffffu) != gen)\n        {\n            fail(LinkErr::UnexpectedCompletion, \"send", "false)\n        {\n            fail(LinkErr::UnexpectedCompletion, \"send"),
    ("no-completion-state-check", "sslots[slot].state != SlotState::Posted || (sslots[slot].gen", "(sslots[slot].gen"),
    ("send-slot-released-at-post", "        ++posted_send_count;\n        st.max_posted_sends = std::max(st.max_posted_sends, posted_send_count);", "        ss.state = SlotState::Free;\n        free_send.push_back(slot);"),
    ("no-send-completion-timeout", "t - ss.posted_at >= cfg.send_completion_timeout_ms", "false"),
    ("no-peer-failure-threshold", "t - last_rx >= cfg.failure_threshold_ms)", "false)"),
    ("no-no-progress-timeout", "outstanding() && t - last_progress >= cfg.no_progress_timeout_ms", "false"),
    ("no-heartbeat", "now - last_tx >= cfg.heartbeat_interval_ms && can_pure_ctl()", "false"),
    ("unbounded-pure-control", "(ctl_sent - ctl_peer_ack) < kMaxUnackedPureControl && !free_send.empty()", "!free_send.empty()"),
    ("no-stream-offset-check", "if (h.value != ch.received_total)\n            {", "if (false)\n            {"),
    ("no-window-bound-check-on-data", "if (ch.received_total + h.payload_len > ch.advertised_window)", "if (false)"),
    ("cancel-recv-always-clean", "if (it->filled == 0 && ch.advertised_window <= start)", "if (true)"),
    ("cancel-send-always-clean", "if (it->off == 0 && !it->ctx)", "if (true)"),
    ("no-zero-length-send-completion", "while (!ch.sendq.empty() && ch.sendq.front().len == 0)", "while (false)"),
    ("recv-copy-ignores-offset", "                else\n                    std::memcpy(in_head ? r.head + r.filled : r.ptr + (r.filled - r.head_len), src, n);", "                else\n                    std::memcpy(in_head ? r.head + r.filled : r.ptr, src, n);"),
    ("no-receive-repost", "        repost(slot);\n        if (!live()) return;", "        if (!live()) return;"),
    ("no-processed-count", "        if (is_data_class(h.type))\n            ++data_processed;", "        if (is_data_class(h.type))\n            ;"),
    ("no-abort-notification", "if (notify_peer && was_live) send_abort(e, msg);", "if (false && notify_peer && was_live) send_abort(e, msg);"),
    ("no-shutdown-deadline", "else if (t >= close_deadline)", "else if (false)"),
    ("pools-freed-with-outstanding-slots", "if (m.regs_done && quiescent)", "if (m.regs_done)"),
    ("no-fail-all-ops", "            if (s.ctx && !(e == LinkErr::PeerClosed && s.ctx->all_emitted)) finish_op(s.ctx->op, OpStatus::Failed, e, msg);", "            {}"),
]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run(cmd, log, timeout):
    t0 = time.time()
    with open(log, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=ROOT, preexec_fn=os.setsid)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
            rc = "timeout"
    return rc, time.time() - t0


def classify(rc, log):
    text = open(log, errors="replace").read()
    fails = [m for m in re.finditer(r"FAIL\[(INV|LIVE)\] \[([^\]]*)\]", text)]
    if fails:
        first = fails[0]
        return ("direct-invariant" if first.group(1) == "INV" else "bounded-liveness"), first.group(2), len(fails)
    if rc == "timeout":
        return "infra-timeout", "", 0
    if "Sanitizer" in text or (isinstance(rc, int) and rc < 0) or rc not in (0,):
        return "crash", "", 0
    return "SURVIVED", "", 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    bd = os.path.join(ROOT, a.build_dir) if not os.path.isabs(a.build_dir) else a.build_dir
    logs = os.path.join(bd, "mutation-logs")
    os.makedirs(logs, exist_ok=True)
    original = open(SRC).read()
    h0 = sha(SRC)
    results = []
    try:
        # sanity: the unmutated tree must pass
        for name, old, new in ([("baseline", None, None)] + MUTANTS):
            if a.only and name not in a.only and name != "baseline":
                continue
            d = os.path.join(logs, name)
            os.makedirs(d, exist_ok=True)
            if old is not None:
                if original.count(old) != 1:
                    results.append((name, "invalid-mutant (pattern occurs %d times)" % original.count(old), "", 0, 0.0))
                    continue
                open(SRC, "w").write(original.replace(old, new, 1))
            else:
                open(SRC, "w").write(original)
            rc, bt = run(["cmake", "--build", bd, "--target"] + TESTS + ["-j%d" % a.jobs], os.path.join(d, "build.log"), 900)
            if rc != 0:
                results.append((name, "build-error", "", 0, bt))
                continue
            verdict, where, count, total = "SURVIVED", "", 0, 0.0
            for t in TESTS:
                exe = os.path.join(bd, "tests/verbs", t)
                rc, dt = run([exe], os.path.join(d, t + ".log"), a.timeout)
                total += dt
                v, w, c = classify(rc, os.path.join(d, t + ".log"))
                if v != "SURVIVED":
                    verdict, where, count = v, t + ": " + w, c
                    break
            results.append((name, verdict, where, count, total))
            print("%-40s %-18s %s (%d fail lines, %.1fs)" % (name, verdict, where, count, total), flush=True)
    finally:
        open(SRC, "w").write(original)
        assert sha(SRC) == h0, "source not restored"
        subprocess.call(["cmake", "--build", bd, "--target"] + TESTS + ["-j%d" % a.jobs], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, cwd=ROOT)
    with open(os.path.join(logs, "summary.json"), "w") as f:
        json.dump([dict(mutant=r[0], verdict=r[1], first_failure=r[2], fail_lines=r[3], seconds=round(r[4], 1)) for r in results], f, indent=1)
    survived = [r[0] for r in results if r[1] == "SURVIVED"]
    base = [r for r in results if r[0] == "baseline"]
    print("baseline:", base[0][1] if base else "n/a", "| survivors:", survived or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
