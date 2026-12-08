# AGENTS.md — rules for coding agents in this repository

This repository is a fork of `mjjjjaazing/spark-ergo` (Apache-2.0). It adds a second
target: Amazon Ergo on ONE x86 host with several PCIe Blackwell cards (first target:
4× RTX PRO 6000 Blackwell, `sm_120a`). The result is meant to be published as a
recipe other people can run on their own machines.

## Goals, in this order

1. **Quality.** No change may lower output quality unnoticed. Compare against a
   reference (quality gate, numerical parity tests) before and after.
2. **Context.** Target for daily use is about 500,000 tokens per request. Never
   truncate silently; report the limit that was actually validated.
3. **Speed.** Single request and concurrent requests (4 and 8) and time to first
   token are judged together. Do not buy one with a hidden loss in another.

Speed only counts when 1 and 2 hold.

## Portable by configuration, not hardwired

- Nothing machine-specific in code: no hostnames, IP addresses, GPU UUIDs, private
  paths, user names. Machine facts go into profiles in `config/` and example files.
- Card count, memory per card, host RAM, model paths, context size and KV budget are
  profile settings. Tuning constants that depend on the GPU architecture are selected
  by architecture, with the Spark (`sm_121a`) path kept working.
- Documentation and comments in English, neutral examples (`/models/...`,
  `gpu-host`). No internal names in docs, commit messages or test data.
- Keep the upstream license, notices and attribution. Mark what this fork changed.

## How to work

- One hypothesis, one focused change, one short bounded test run, then compare under
  the same conditions. Keep it or revert it.
- Every measurement leaves a result file with command, profile, hardware, commit and
  date. Missing measurements are not passes and not zeroes.
- Record rejected experiments with the reason, so nobody repeats them blind.
- Determine run-to-run noise first; believe smaller differences only from an A/B run.
- Plan KV cache, prefix cache, scratch and safety headroom first, then decide how
  many expert weights stay on the cards.
- Mark anything not verified on a GPU with `UNVERIFIED(<arch>)` and list it in the
  port notes. Never report "works" for something that was only compiled.

## Safety

- Do not stop, restart or reconfigure a running inference service. Refuse to load
  when the cards do not have enough free memory instead of evicting something.
- No downloads, no pushes, no publishing from inside an agent session unless the
  task says so explicitly.
