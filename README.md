# RxnForge 0.1

A reactive machine-learned force field for molecular chemistry, with reaction-path, rate-constant and kinetics tools.

    E = (1 - a) E[MACE-OMol] + a E[g-xTB] + sum over atoms of a learned correction,    a = 0.24

The correction is a sparse Gaussian process on MACE-OMol's per-atom features. It is trained directly on
**coupled-cluster barriers and reaction energies** (BH9 and W1-SN2-BH, 3,228 values), not on DFT total energies.
Charge and spin enter through both parent models, so ions and radicals are supported. Forces are analytic.

## Accuracy: mean absolute error, kcal/mol, against coupled-cluster references

| Test | n | RxnForge | MACE-OMol | g-xTB |
|---|---|---|---|---|
| BH9 barriers, held-out groups (nested cross-validation) | 898 | **1.70** | 2.27 | 3.71 |
| BH9 barriers, whole reaction class held out | 898 | **1.93** | 2.27 | 3.71 |
| Nine external sets, pooled, scored once | 324 | **1.53** | 1.99 | 3.49 |
| - CYCLO70 cycloadditions | 140 | **1.13** | 2.52 | 3.48 |
| - the other eight sets, pooled | 184 | 1.84 | **1.60** | 3.50 |
| - CRBH14 cycloreversions | 14 | 2.72 | **0.73** | 4.64 |
| PCONF21 peptide conformers | 18 | **0.51** | 0.55 | 1.46 |
| Amino20x4 amino-acid conformers | 80 | **0.18** | 0.23 | 0.50 |

Retraining with the released scripts reproduces these within about 0.1 (CRBH14: 0.3), because inducing atoms are sampled.
![benchmark](docs/benchmark.png)

UMA and AIMNet2-rxn were not run (weights not reachable); `scripts/compare.py` scores them on the same reactions.

## Know these limits

- It does not beat MACE-OMol on every reaction type. Outside the training chemistry the gain can vanish or reverse:
  with all SN2 data left out, SN2 error is 3.36 against MACE-OMol's 2.68.
- Rare large failures are inherited from MACE-OMol (worst BH9 case in cross-validation: 82 kcal/mol). Watch
  `calc.results["disagreement"]`. On BH9, 26 of 898 barriers where the parents differ by over 10 kcal/mol have a mean
  error of 7.7, the rest 1.5.
- OH + CH4: barrier 4.0 against a 6.3 reference, so the room-temperature rate constant is 100 to 500 times the
  measured value, depending on how one floppy mode is treated. Treat absolute rates as order-of-magnitude at best.
- No periodic systems or transition metals were tested. It is not a protein-folding model: peptide *energies* are good, but
  folding needs microseconds of sampling, and structure prediction is a different task (AlphaFold, Boltz).
- Every correction was trained at fixed published geometries. On 14 small saddles, 13 were relocated as true first-order
  saddles (median worst bonded-distance change 0.03 A, largest 0.30 A).

## Install

    pip install -r requirements.txt
    # g-xTB: unpack the Linux binary from https://github.com/grimme-lab/g-xtb
    export XTB_EXE=/path/to/xtb-6.7.1/bin/xtb
    # MACE-OMol weights: release mace_omol_0 of https://github.com/ACEsuit/mace-foundations
    export MACE_OMOL=/path/to/MACE-omol-0-extra-large-1024.model

## Use

    from rxnforge.calculator import RxnForge
    atoms.calc = RxnForge(charge=-1, mult=1)              # any ASE optimiser or dynamics

    from rxnforge import paths, kinetics
    res = paths.profile(reactant, product, lambda: RxnForge(-1, 1))   # NEB, saddle, IRC, transient complexes
    kinetics.gibbs, kinetics.tst, kinetics.eckart, kinetics.Network   # free energies, k(T), tunnelling, time courses

See `examples/barrier_and_rate.py`. Retrain: `scripts/prepare.py`, then `scripts/train.py`; `slurm/train.sbatch` runs both.

## Next steps that would matter most

1. Score UMA and AIMNet2-rxn with `scripts/compare.py`.
2. Add training reactions where it loses: cycloreversions and hydrogen abstraction by small radicals.
3. Fine-tune the foundation model itself on Transition1x forces (GPU), then refit this head.
4. Collect a new sealed test set: the nine external sets have been seen once and must not be tuned on.

## Licences and data

MACE-OMol weights are under the Academic Software Licence (non-commercial) and are not included; the head was derived
from its features. Reference data: BH9 (10.1021/acs.jctc.1c00694), W1-SN2-BH (10.1021/acs.jpca.6c00424), CYCLO70
(10.1021/acs.jctc.5c00925), GSCDB138 (arXiv:2508.13468), via github.com/aoterodelaroza/refdata (GPL-3).
g-xTB: 10.26434/chemrxiv-2025-bjxvt.

## Author

Gokaran Shukla (gokaran.shukla@gmail.com)
