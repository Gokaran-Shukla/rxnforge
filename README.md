# RxnForge 0.2

A reactive machine-learned force field for molecular chemistry, with reaction-path, rate-constant and kinetics tools.
It handles neutral molecules, ions and radicals, in the gas phase or in implicit solvent.

    d = E[MACE-OMol] - E[g-xTB] - offsets                                    mismatch of the two parent models
    E = E[g-xTB] + offsets + s(d) * ( (1 - a) d + learned correction )       a = 0.21

- **Learned correction**: a sparse Gaussian process on MACE-OMol's per-atom features, trained directly on 4,701
  **coupled-cluster** barriers and reaction energies, not on DFT total energies.
- **Failure guard** s(d): MACE-OMol collapses on some small cations (errors of 25 to 205 kcal/mol for 18 of about 300
  polyatomic cations tested; reproduced with its official calculator). The mismatch shows this without any reference
  data, and the model then hands over smoothly to g-xTB.
- Forces are exact derivatives, also inside the guard window.

![benchmark](docs/benchmark.png)

## Accuracy: mean absolute error (largest error) in kcal/mol against coupled cluster

| Test | n | RxnForge 0.2 | MACE-OMol | g-xTB |
|---|---|---|---|---|
| BH9 barriers, grouped cross-validation | 898 | **1.58** (21) | 2.27 (107) | 3.71 (22) |
| W1-SN2-BH barriers, grouped cross-validation | 1881 | **0.49** (5) | 2.68 (10) | 5.40 (26) |
| Nine more barrier sets, grouped cross-validation | 324 | **1.13** (7) | 1.99 (8) | 3.49 (14) |
| the same nine sets, none of them in training | 324 | **1.34** (9) | 1.99 (8) | 3.49 (14) |
| MOBH28 organometallic barriers, sealed, scored once | 56 | **2.70** (14) | 3.19 (15) | 3.81 (15) |
| ORBH35 barriers, sealed, scored once | 35 | 4.08 (15) | 4.10 (18) | 6.01 (30) |
| RC21 radical-cation reactions, cross-validation | 21 | **3.39** (11) | 56.99 (210) | 5.21 (12) |
| PCONF21 peptide conformers | 18 | 0.62 | **0.55** | 1.46 |
| Amino20x4 amino-acid conformers | 80 | **0.19** | 0.23 | 0.50 |

The nine sets had been scored once with version 0.1, so they were not blind any more. UMA and AIMNet2-rxn have **not** been
compared yet: `slurm/gpu1_compare.sbatch` does that. Until then no claim of being the best model is justified.

## Know these limits

- Not better everywhere: with no cycloreversions in training, CRBH14 error is 2.34 against MACE-OMol's 0.73. For general
  reaction energies (FH51, ISO34, CR20) it is equal or slightly worse.
- Ten of 898 BH9 barriers are still wrong by more than 10 kcal/mol.
- Rate constants: OH + CH4 at 298 K comes out about 26 times faster than measured (1.7e-13 against 6.4e-15 cm3/molecule/s),
  because the barrier is 1.5 kcal/mol too low. With the reference barrier the same machinery is within a factor of 2.5.
- Metals: the correction never saw a metal; organometallic results come from the parents and the ligand atoms.
- The guard is off for elements outside H, Li, B, C, N, O, F, Al, Si, P, S, Cl, Br, and for single atoms.
- Molecules only: no periodic solids or surfaces. Not a protein-folding model: peptide energies are good, but structure
  prediction is a different task (AlphaFold, Boltz).

## Install

    pip install -e .
    # g-xTB: unpack the Linux binary from https://github.com/grimme-lab/g-xtb
    export XTB_EXE=/path/to/xtb-6.7.1/bin/xtb
    # MACE-OMol weights: release mace_omol_0 of https://github.com/ACEsuit/mace-foundations
    export MACE_OMOL=/path/to/MACE-omol-0-extra-large-1024.model

## Use

    rxnforge profile reactant.xyz product.xyz -q -1 -o run1      # path, saddle, both minima, barriers, rate constants
    rxnforge ts guess.xyz -o ts.xyz -m 2                         # also: energy, opt, md; --solvent water; --fast (g-xTB only)

    from rxnforge.calculator import RxnForge
    atoms.calc = RxnForge(charge=-1, mult=1, solvent="water")    # any ASE optimiser or dynamics
    atoms.calc.results["guard"], atoms.calc.results["mismatch"]  # 1 = full model in use, 0 = g-xTB fallback

    from rxnforge import paths, kinetics
    paths.neb, paths.saddle, paths.irc, paths.variational        # transient complexes: paths.profile
    kinetics.gibbs(rotors=, elec=), kinetics.tst, kinetics.eckart, kinetics.Network

## GPU cluster: compare, fine-tune, refit

    PYTHON=/path/to/python3.12 bash slurm/setup_env.sh   # once, on a login node
    bash slurm/get_uma.sh          # once, after accepting the UMA terms on Hugging Face
    bash slurm/submit_all.sh       # or submit the three jobs one by one

1. `gpu1_compare`: UMA-S 1.2.1, UMA-M 1.1 and AIMNet2-rxn on exactly the same reactions.
2. `gpu2_finetune`: fine-tunes MACE-OMol on Transition1x forces and coupled-cluster reactions. Transition1x is at a lower DFT
   level, so a separate auxiliary head absorbs that difference. Resubmit to resume.
3. `gpu3_refit`: refits the correction on the fine-tuned model. Only ORBH35 and MOBH28 are independent tests at that point,
   because the fine-tuning has seen the other training sets.

The fine-tuning code was tested for a few steps on a CPU with a small synthetic file in Transition1x layout, not yet on a GPU or
the real data. The UMA and AIMNet2-rxn branches of `scripts/compare.py` have not been run either.

## Data and licences

MACE-OMol weights are under the Academic Software Licence (non-commercial) and are not included; the correction was derived from
its features. Reference data via github.com/aoterodelaroza/refdata (GPL-3): BH9 (10.1021/acs.jctc.1c00694), W1-SN2-BH
(10.1021/acs.jpca.6c00424), CYCLO70 (10.1021/acs.jctc.5c00925), GSCDB138 (arXiv:2508.13468). g-xTB: 10.26434/chemrxiv-2025-bjxvt.
Transition1x: 10.1038/s41597-022-01870-w.

## Author

Gokaran Shukla (gokaran.shukla@gmail.com)
