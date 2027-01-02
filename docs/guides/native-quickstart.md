# Using the experimental native transport (Thunderbolt-RDMA) with BoltCCL 0.9.0

BoltCCL moves tensors between two machines. By default it uses ordinary TCP. With the companion **Thunderbolt-RDMA** driver (a separate project, version 0.3.0) you can let two machines talk over a Thunderbolt cable with direct memory access instead; BoltCCL calls this the *native* transport.

**What is supported and what is not.** TCP is the ordinary, supported path. The native transport is **experimental** in this release: it has been tested on one pair of machines (a Linux PC and an Apple silicon Mac mini on one Thunderbolt 4 cable) and has known reliability problems (see [Known limits](#known-limits)). Use it only if you can restart your job, read a kernel log on both machines and, if it comes to that, power-cycle the Linux machine. Everything below that is not stated as tested is untested.

Nothing about installing BoltCCL changes your network. Installing the Thunderbolt-RDMA driver does not turn anything on either: you switch the native transport on yourself, deliberately, and you switch it off again the same way.

## How BoltCCL chooses a transport

| You set | BoltCCL does |
|---|---|
| nothing (`BOLTCCL_TRANSPORT` unset) | uses native **only if** this machine has a Thunderbolt-RDMA device that you have activated and the other machine can use it too; otherwise TCP, quietly. If native was possible but cannot be used (for example the driver refuses it), TCP with one line on standard error saying why |
| `BOLTCCL_TRANSPORT=tcp` | always TCP |
| `BOLTCCL_TRANSPORT=auto` | prefers native, falls back to TCP with a notice |
| `BOLTCCL_TRANSPORT=native` | native or an error; never TCP |

The choice is made once, when the communicator is created. BoltCCL never switches transport while a job is running. More than two machines always use TCP.

## Install

1. **BoltCCL.** Download the archive for your platform. There are two kinds: the plain archive (TCP only; no extra dependencies) and the `-native` archive (also contains the native transport; needs the system Verbs library from rdma-core on the machine, `libibverbs.so.1` on Linux). Without an activated driver the `-native` archive behaves exactly like the plain one.
2. **Thunderbolt-RDMA** (Linux machine only; optional). Follow that project's install guide: it copies the kernel modules, the provider library and the tools into place and **loads nothing**.
3. The Mac side uses Apple's own Thunderbolt RDMA support; no driver of ours is installed there.

## Switch the native transport on (deliberately)

On the Linux machine, as root (the guide of the driver has the details and the reasons):

```
tbrdma-setup activate --uid <your user id> --ring 160 --bring-link-down
```

This takes the Thunderbolt IP interface down, loads the modules, arms the DMA path and publishes the RDMA device `tbrdma0`. **While it is on, the Thunderbolt cable carries no ordinary network traffic.** Check it with `ibv_devices`.

**You need a second network.** The two machines must reach each other over another route (for example your normal LAN) because BoltCCL's control connection, and any fallback to TCP, use the machine addresses you give it. Use the LAN addresses, not the Thunderbolt addresses, in the rank directory. If the addresses are not reachable and the device is on, BoltCCL's error says so. Selecting TCP does **not** bring the Thunderbolt network back.

### A Mac with several Thunderbolt ports (several RDMA devices)

A Mac exposes one RDMA device per Thunderbolt port (named `rdma_en<N>`, after the network interface of the port). BoltCCL does not guess between them. If the Mac has more than one device and you set nothing, the Mac rank prints one line on standard error that starts with `boltccl: rank ... uses TCP with rank ...` and names the several devices and `BOLTCCL_VERBS_DEVICE`, and both machines continue on TCP. Nothing is damaged; native is simply not used.

To use native, set `BOLTCCL_VERBS_DEVICE=rdma_en<N>` **on the Mac only**, where `en<N>` is the port the cable is plugged into (the member of the Thunderbolt bridge that shows `status: active` in `ifconfig bridge0` and `ifconfig en<N>`; do not open an RDMA context just to find out). Set nothing else: the transport, slot size and pipeline settings stay unset and the shipped profile applies. On a machine with exactly one device nothing is needed. Linux needs nothing: it uses the single `tbrdma0` device. Every hardware test so far named the Mac device explicitly (`rdma_en3` on the test machine).

### Wait until the Mac port is active (before starting the application)

After `tbrdma-setup activate` the Mac's RDMA port does not become active at once, and BoltCCL refuses to use a port that is not active (`port 1 of the Verbs device is not active`; both machines then continue on TCP). The lab scripts that ran native on this hardware pair always waited for it: they ask the Mac for the port state once per second and give up after 30 seconds. Do the same before you start the application. On the Mac:

```
ibv_devinfo -d rdma_en<N> | grep state
```

Start the application only when it prints `PORT_ACTIVE`. This opens a short-lived RDMA context on the Mac; it does not change anything. If the state is still not `PORT_ACTIVE` after 30 seconds, or the Thunderbolt link is lost meanwhile (the Mac port reads `PORT_DOWN` again, or Linux no longer lists the Thunderbolt device), do not start the application: end everything and run `tbrdma-setup deactivate --bring-link-up`, then report it. Do not retry in a loop. Note that `ibv_devices` on the Linux machine only shows the Linux device; it says nothing about the Mac port. How long the port needs after activation has been observed to be a few seconds in the lab (which waited at least three seconds before its first query); the packaged order of the activation has not yet been measured on this point.

Then start your application on both machines as usual, with nothing set.

## Switch it off (always do this in order)

1. End your applications **normally on both machines** (let them finish or shut them down in their own way; do not kill them while they transfer).
2. Wait 25 seconds after the last one has ended.
3. On the Linux machine: `tbrdma-setup deactivate --bring-link-up`. It detaches the device, tears the DMA path down, confirms that, unloads the two Thunderbolt-RDMA modules and brings the Thunderbolt network back. It does **not** unload shared RDMA infrastructure that the activation loaded (`ib_uverbs`, `ib_uverbs_support`, `ib_core`): other software may use them, so they may stay loaded. They are harmless; if you want them gone and nothing else uses them, remove them with plain `sudo modprobe -r ib_uverbs ib_uverbs_support ib_core` (never force an unload). If it reports that the teardown was **not confirmed**, do nothing else: do not unload or bring the interface up by hand, and reboot.

A process that is killed or a cable that is pulled while native is running leaves the path blocked ("quarantined"): the driver refuses new connections until the DMA path has been torn down completely and armed again. That is by design (it protects the data). Recovery after such a loss is **not guaranteed**: if `deactivate` cannot confirm the teardown, or the Thunderbolt link is gone, reboot, and if the link does not return after a reboot, shut the Linux machine down, remove power for about 30 seconds and start it again. No tool in this release resets the Thunderbolt controller.

## Performance, as tested

On the one tested pair, with 16 KiB slots, the receive ring at 160, 2 MiB chunks and the settings of the default profile, using PyTorch data-parallel training: in a training-style workload that waits on the link often, per-step time was about 7% lower than TCP in the three sessions that were valid out of eight (median ratio 0.9342); in a lean training step that is dominated by bulk throughput, native was **not faster** than TCP (median 1.0556, within the allowed 1.10). Streaming and small messages are slower than TCP. These numbers belong to that setup; do not expect them elsewhere.

## Known limits

* **Unexplained receive errors.** The Mac sometimes reports a receive error while the Linux driver sees nothing wrong. It has been seen in several test campaigns, including after an abrupt peer kill. We do not know the cause and do not say which component is at fault. Each time, the job reported an error; no run produced wrong output undetected.
* **Abrupt loss** (a killed process, a pulled cable) can block the path until a full teardown and re-arm, and may need a reboot or a power cycle.
* One machine pair, two ranks. vLLM with native transport and the multi-communicator "hub" are not supported in this release (vLLM works with TCP). **If you build the vLLM adapter against BoltCCL 0.9.0 and have activated the driver, set `BOLTCCL_TRANSPORT=tcp` for vLLM.**
* The test record, including one stage that failed, is in the [validation page](../validation/0.9.0.md).

## Upgrading from 0.7.x

* **Both machines must run 0.9.0** to use native: the native handshake changed (version 1 to 2), so a 0.9.0 rank and a 0.7.x rank use TCP with each other (a notice appears if you asked for native; an unset transport stays quiet).
* TCP behaviour, the C API (version 1) and the wire protocol (4) are unchanged. Applications built against 0.7.x keep working with TCP.
* Python adapters (PyTorch, vLLM, Exo) published so far carry their own copy of an older BoltCCL and are not affected by this release.

## Troubleshooting

| Symptom | What it means and what to do |
|---|---|
| Job runs on TCP although native is activated | `BOLTCCL_PROFILE_REPORT=1` prints the reason. Common: the Mac port was not yet `PORT_ACTIVE` when the application started (wait for it, see above), the other machine is not on 0.9.0, the receive ring is not 160 (activate with `--ring 160`), the path is quarantined (see `isolation` below), more than two ranks |
| Error that the rank addresses are unreachable and a Thunderbolt-RDMA device is published | you gave Thunderbolt addresses while the DMA path is armed: use the LAN addresses |
| Several Verbs devices error on the Mac | set `BOLTCCL_VERBS_DEVICE` |
| Connection refused with a message about quarantine | `cat /sys/class/infiniband/tbrdma0/isolation`; end all applications on both machines, `tbrdma-setup deactivate`, wait, `tbrdma-setup activate` again |
| `deactivate` says the teardown was not confirmed | reboot; do not unload anything by hand |
| Thunderbolt link gone after a failure | reboot; if still gone, power-cycle the Linux machine (about 30 s without power) |

## Remove completely

`tbrdma-setup deactivate --bring-link-up`, then the driver's `install.sh --uninstall --yes`; delete the BoltCCL archive directory. Nothing else was installed.
