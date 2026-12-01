# Architecture

The local harness wiring runs official OpenCode on the WSL host inside an isolated Bubblewrap filesystem and PID namespace. OpenCode owns prompt construction, tool decisions and the tool loop. A loopback-only Linux network namespace connects it to the pinned llama.cpp process. The agent can see its fresh workdir, dependencies and provider configuration. The model file, host home, Modal credentials and verifier files are outside its mounts. The verifier starts in a separate namespace after the agent exits and uses the upstream binary reward.

```mermaid
sequenceDiagram
    participant A as OpenCode in isolated workspace
    participant P as Spark policy endpoint
    participant V as Independent verifier
    participant T as TRL policy update
    loop Native interactions
        A->>P: Actual chat prompt and tools
        P-->>A: Sampled assistant action
        A->>A: Execute permitted tool
    end
    A->>V: Candidate workspace after agent exit
    V-->>T: Binary reward and provenance
    P-->>T: Exact token IDs, sampled log probabilities and action masks
    T->>P: Next adapter version after four complete episodes
```

In this diagram the first three participants describe the local wiring. The trainer interaction is the planned BF16 architecture and requires its own gates. The proposed policy process loads the pinned Spark snapshot and only the adapter tensors are trainable. The separate broker process owns OpenEnv capture and Harbor lifecycle. Exact provider-to-broker token capture and private Modal transport remain to be exercised.

Synchronous TRL computes rewards and group advantages over four logical episodes for the same task, initial state and policy. The implemented prefix mapping accepts a turn only if the next prompt begins with the entire previous prompt and generated sequence. It masks intervening tool observations, ignores auxiliary branches and refuses forks. A fork-aware adaptation needs to retain per-episode normalization over disconnected token rows. TRL's async fork collation is an upstream reference and the default async launcher requires two devices.

The single GPU design stages model inference and backward passes sequentially. The experimental policy uses the same model object across phases, with inference caches released before backward. An optimizer step must change the adapter hash and logits, and a later native episode must identify the new policy. The GPU memory/time profile and actual update behavior need a pilot measurement.
