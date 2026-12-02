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

In this diagram the first three participants describe the local wiring. The BF16 worker loads the pinned Spark snapshot and only the adapter tensors are trainable. The separate broker process owns OpenEnv capture and Harbor lifecycle. A local BF16 request provided identical engine and OpenEnv token records. On Modal, a disposable sandbox proved reachability to one allowlisted TLS hostname and denied unrelated egress. The live pilot connects these components.

The synchronous adapter computes group advantages over four logical episodes for the same task, initial state and policy with TRL's group standard deviation definition. It passes each distinct action path to the stock TRL loss with the behavior log probabilities and action mask. Each row contributes its fraction of episode action tokens times one quarter. Together those weights give each episode the same total contribution even when a later prompt diverges from an earlier prefix. No assistant content is retokenized. TRL's loss and optimizer behavior passed a CPU fixture with deliberately forked trace data and mixed or tied rewards.

The same L40S and model object run generation, replay, backward and the optimizer sequentially. The request's generation cache ends with the request; PyTorch can retain reserved memory in its allocator. NVML reports memory used by the device, while PyTorch reports its own peak tensor allocation. In the sealed f pilot these peaked at 42,515 MiB and 12,465,158,144 bytes, respectively. NVML samples are on the function's elapsed clock. The f run lasted 666.27 function seconds; its one backward and optimizer phase took 89.30 s. The sampled device peak has no exact per-phase attribution in the raw record. [Hardware and optimizer measurements](../reports/modal/summary.json)

The optimizer changes only the active LoRA parameters. Each scored rollout records the optimizer step and the hash of the adapter it used; the endpoint stamps the same policy ID onto each exact engine response. The terminal evidence checks this against the saved optimizer transition and sealed trace. Evaluation loads the chosen checkpoint from disk in a new process. The same GPU policy object serves both arms with the adapter disabled for the first arm and enabled for the second.
