# Experimental Verbs protocol prototype (BCCL-1)

Hardware-independent prototype of the protocol a native Verbs transport would use: UC SEND/RECV on one QP, logical channels, explicit receive readiness, receiver credits, segmentation, sequence numbers, bounded shutdown. It runs against a deterministic mock Verbs fabric (`mock_verbs.*`) that follows the BoltDMA capability contract (one-frame receive bucket, silent drop without a posted receive, local-only send completion, flush on QP error).

It is not part of libtbccl: it does not link it, is not installed, and no transport selection can reach it. Build and test:

```sh
cmake -S . -B build-verbs-proto -DCMAKE_BUILD_TYPE=Release -DTBCCL_BUILD_EXPERIMENTAL_VERBS_PROTO=ON
cmake --build build-verbs-proto --target verbs_proto_test -j8
ctest --test-dir build-verbs-proto -R verbs_proto_test --output-on-failure
```

Protocol and design rationale: the BCCL-1 architecture proposal in the engineering-history repository. `Endpoint::progress()` must be driven by exactly one thread; the other methods may be called from any thread.
