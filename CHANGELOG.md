# Changelog

## v1.1

- Backported Mike Hjazeen's [DSpark prefix-cache fix](https://github.com/mjjjjaazing/spark-ergo/commit/73cb08f) for the shared TP4 PCIe KV pool.
- Made `tp4-pcie-exl3-250-500k-v11` the launcher default with 8,192-token retention, cache-backed draft blocks and RS minimum 16. The v1.0 profile remains selectable with `PROFILE=tp4-pcie-exl3-250-500k`.
- Measured 85.66% first-probe hits after cold 40,960- and 106,496-token producers, up from 0%. Probe latency fell from about 17.0 s to 2.57 s. Exact 250k and 480k needles and the six-task quality suite passed.
- Measured 142.61 versus 142.86 tok/s at 250k in a fixed-history repeat control. Accepted tokens per draft step were 5.119 in both arms. The 480k pressure probe had zero hits in both arms.

- The launcher reuses complete packs and TP4 shards from configured absolute paths, checks space only for missing artifacts, and skips source tokenizer downloads when the shards already have valid tokenizers.

## v1.0

- Initial single-host PCIe release for four RTX PRO 6000 Blackwell cards.
