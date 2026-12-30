# Historical release drift corpora

These cases compare local release artifacts with the same input and runtime.
Run the commands from the repository root using an environment with the
current `sft-wick compare-versions` command.

## Spatially varying white noise, v0.8.1 to v0.9.0

The [ledger](../../docs/verification/v090/release_drift.json) compares the
released 0.8.1 wheel with the 0.9.0 wheel built locally with Hatchling 1.33.0.
One common Brownian motion drives `X(x,t) = (1+x) W(t)`, so at unit time
the covariance is `(1+x)(1+y)`. Both cases use the same custom white-noise
kernel and a zero coloured term. `custom` uses each version's default
symmetry and `general` explicitly keeps both positions. Four of the nine
default rows move towards the analytic result. All nine controls are unchanged.

```sh
drift_run=$(mktemp -d)
sft-wick compare-versions tools/drift_corpus/v081-v090.yaml \
  --baseline /path/to/sft_wick-0.8.1-py3-none-any.whl \
  --candidate /path/to/sft_wick-0.9.0-py3-none-any.whl \
  --declared tools/drift_corpus/v081-v090-declared.yaml \
  --references tools/drift_corpus/v081-v090-references.yaml \
  --gate default-change --json "$drift_run/v081-v090.json"
python tools/release_ledger.py "$drift_run/v081-v090.json" \
  --output-dir docs/verification/v090 --check
```

## Default covariance routing, v0.7.0 to v0.8.0

The [published ledger](../../docs/verification/v080/release_drift.json)
compares the released v0.7.0 wheel and the v0.8.0 release-candidate wheel. It covers two Demo 1
orders that use direct exponential-noise covariance, one Gaussian-noise
variance that uses the new closed form, and six unchanged Brownian controls.
The independent reference calculation is in `v080/reference.py`. The fixed
GL8 Demo 1 result tests the effect of changing covariance lookup at fixed
order, while the reference integrates the order-two coefficient adaptively.
Use the runtime versions and wheels identified in the JSON to reproduce it.
The candidate wheel was built with Hatchling 1.33.0 and
``SOURCE_DATE_EPOCH=1796069259``. The recorded hash identifies those measured
wheel bytes, including their package metadata.

```sh
drift_run=$(mktemp -d)
python tools/drift_corpus/v080/reference.py
sft-wick compare-versions tools/drift_corpus/v070-v080.yaml \
  --baseline /path/to/sft_wick-0.7.0-py3-none-any.whl \
  --candidate /path/to/sft_wick-0.8.0-py3-none-any.whl \
  --declared tools/drift_corpus/v070-v080-declared.yaml \
  --references tools/drift_corpus/v070-v080-references.yaml \
  --gate default-change --json "$drift_run/v070-v080.json"
python tools/release_ledger.py "$drift_run/v070-v080.json" \
  --output-dir docs/verification/v080 --check
```

This numerical gate covers selected rows that both releases can run. New
inputs with no baseline syntax and deliberate refusals such as a failed
coarse-table tolerance check have dedicated workflow tests.

## Pinned external time, v0.6.1 to v0.7.0

Use the released v0.6.1 wheel and a source archive of v0.7.0. The expected
change is the finite-node Gauss–Legendre result for the interior pinned time
`t_y = 0.65`. The analytic result is `0.43875`. The Gauss–Legendre endpoint,
QMC, and adaptive-quadrature cases provide controls.

```sh
drift_run=$(mktemp -d)
mkdir "$drift_run/v070"
git archive v0.7.0 pyproject.toml src | tar -x -C "$drift_run/v070"
sft-wick compare-versions tools/drift_corpus/v061-v070.yaml \
  --baseline /path/to/sft_wick-0.6.1-py3-none-any.whl \
  --candidate "$drift_run/v070" \
  --declared tools/drift_corpus/v061-v070-declared.yaml \
  --json "$drift_run/v061-v070.json"
```

Compare this corpus against a source archive of `main` without the historical
declaration for a separate current-release check.

### Reproduce the published reference ledger

The ledger at `docs/verification/release_drift.json` compares the v0.6.1
release wheel with the candidate source tree. The JSON records both artifact
hashes, all input hashes, and the numerical library versions used for the
published measurements. Check out the candidate revision that published the
ledger, or point `--candidate` at a saved copy of its `src` and `pyproject.toml`.
Run with the recorded library versions. The final check verifies the source
fingerprint as well as the numerical results.

```sh
sft-wick compare-versions tools/drift_corpus/v061-v070.yaml \
  --baseline /path/to/sft_wick-0.6.1-py3-none-any.whl --candidate . \
  --declared tools/drift_corpus/v061-v070-declared.yaml \
  --references tools/drift_corpus/v061-v070-references.yaml --gate default-change \
  --json "$drift_run/release.json"
python tools/release_ledger.py "$drift_run/release.json" --check
```

Omit `--check` to publish a new snapshot and its rendered table after
reviewing the full report. To compare deprecation candidates, exercise the
replacement route against the full set of rows served by the old route and
use the calibrated deprecation gate described in the user guide.

## Selected demo channels, v0.5.0 to v0.6.0

The generator retrieves the original YAML and auxiliary modules from the
v0.5.0 tag. It selects a small set of demo 1–3 cells, an L1 demo 4
exponential-pulse FF cell, and a two-component demo 5 white-plus-OU mixing
cell. The declarations cover the expected Gauss–Legendre kink-split changes
and the QMC redraw following the Sobol precision change. Compare these
selected cells individually. The analytic or zero-integration cells and
channels without an active kink can remain unchanged.

```sh
python tools/drift_corpus/prepare_history.py "$drift_run/demo-corpus"
mkdir "$drift_run/v050" "$drift_run/v060"
git archive v0.5.0 pyproject.toml src | tar -x -C "$drift_run/v050"
git archive v0.6.0 pyproject.toml src | tar -x -C "$drift_run/v060"
sft-wick compare-versions "$drift_run/demo-corpus/v050-v060.yaml" \
  --baseline "$drift_run/v050" --candidate "$drift_run/v060" \
  --declared "$drift_run/demo-corpus/v050-v060-declared.yaml" \
  --json "$drift_run/v050-v060.json" --timeout 450
```
