# Confluence

Inference-time correction for order-dependent joint distributions in diffusion imputation.

Install with `python -m pip install -r requirements.txt` from the repository root.

```python
from confluence import Confluence, collect_probes

q, z = collect_probes(streams, direct, second)
correction = Confluence(q, z, b_times, c_times)
completed = correction.correct("BC", first=b_reveal, second=raw_c_samples)
```

Supply eight independent noise quartets in `(U, V, -U, -V)` order.
`direct(stream)` returns the two missing blocks, and
`second(order, reveal, stream)` fills the remaining block using the supplied
stream. A stream includes all the noise used by the sampler. Pass standardized
probe values and integer time labels in block-coordinate order.

To use precomputed probes, pass direct rows in `(B, C)` order and replayed
rows in `(new C, new B)` order to `Confluence`. Both `BC` and `CB` return
completed rows in `(B, C)` order. A single measured first reveal can be reused
across all rows of the second-block ensemble.

[Experimental settings, checkpoint hashes, and result verification](reproducibility/README.md)
