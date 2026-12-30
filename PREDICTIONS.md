# Registered predictions and outcomes

This file records, for each experiment of the paper, the predictions as they were registered before any code was written or any learner was run, and what happened. It is quoted from the authors' working log in chronological order. Removed are internal planning notes, references to unpublished notes and to log files, and machine details; nothing in a registration or a scored outcome has been changed. Pointers to sections, figures and tables use the paper's numbering. Where a note in the log refers to an earlier draft's section numbers, these have been mapped to the paper's.

How to read it:
- **Registration.** An entry marked "predictions registered <date>" was written before the experiment's code or run. Changes made at implementation are dated and were written before the full run.
- **Smoke tests.** These were run on scratch output and inspected only for timings, memory and file structure.
- **Outcomes.** Results entries score every registered clause, failures included. A falsifier that fired is stated as such.
- **Post hoc.** Analyses made after scoring are labelled post hoc or "not registered".
- **Missing files.** Paths name files in `results/`. A few name runs or logs that are not shipped: superseded protocols, caches, or large arrays.

What is not listed:
- the 2026-11-22/24 exploratory runs that preceded registration: the first gauge and solver controls, and the first mechanism analyses (T3). They used an earlier protocol (split by grid point, gap-rule test set). On 2026-11-26 they were rerun under the final protocol (split by eigenvector set, near-boundary test set); those reruns give Table I.
- the runs of the 2020 protocol itself ("E0" below). Later entries reuse E0's training splits and round seeds.

Labels:
- **A1–A8:** the paper's principles.
- **E…:** experiments.
- **H…:** hypotheses, tabulated at the end.
- **E1, E2, E5:** named in some entries and in the hypothesis table. These are the gauge-control designs behind Table I, and they have no registration section of their own:
  - E1: sign, shift, rotation and solver variants;
  - E2: inversion gauges and gauge averages;
  - E5: controlled gauge families.
- **T1–T9:** theory steps:
  - T1, the real standing-wave eigenvectors (Sec. II B);
  - T2, the gauge group (Secs. II C, III);
  - T3, where the winding phase is readable (Sec. V A);
  - T4, the vote as Brillouin-zone sampling (Sec. IV);
  - T5, Zak phase and Wannier centres (Sec. IX);
  - T6, disorder and open boundaries (Sec. V B);
  - T7, the QWZ Chern insulator (Sec. VII);
  - T8, attribution geometry (Sec. VI, Appendix B);
  - T9, information limits (Sec. IV).


## Lattice-size check

Lattice-size check, predictions registered before generating any data (2026-11-24). Sizes L = 51 (odd), 70, 90, 110 cells; default numpy gauge and parity gauge about cell 0; X features, paper protocol, 100 rounds; plus `experiments/t3_mechanism.py --n-cells L`. P1 (solver anchoring): numpy picks beta = 0 and pi/2 (anchored at A_0) at every L; A sites alone at the majority baseline. P2 (antipodal copy, even L): the numpy signature's weight sits in the neighbourhoods (±1 cell) of cell 0 and cell L/2: cells 35, 45, 55 for L = 70, 90, 110; top-6 share stays sparse (>= 0.4). P3 (odd L = 51): no antipodal copy (translation by (L−1)/2 is not ±1 on eigenvectors), so no peak near cells 25–26; the weight concentrates near cell 0. P4 (parity gauge, top peak): the top site is the inversion centre A_0 at every L, and it alone gives the same per-eigenvector accuracy as at L = 50 (~0.79), independent of L. P5 (aliasing): two-site accuracy (A_0, A_m) decreases with gcd(m, L): gcd 1–2 high (>= 0.93), gcd >= 5 low (<= 0.85); L = 70: low at multiples of 5 and 7; L = 90: low at multiples of 5 and 9, gcd 3 intermediate; L = 110: low at multiples of 5 and 11; L = 51: low at multiples of 17, gcd 3 intermediate. P6: the measured parity-gauge secondary peaks are drawn from the high-accuracy partners (no peak at a blind partner).

Lattice-size check, results (2026-11-25; `results/e0/ssh1_L{51,70,90,110}_periodic_numpy_g81/X`, `results/e1/..._parity_cell0/X`, `results/t3/ssh1_L{L}_periodic_numpy_g81/`). Accuracies stay at the 50-cell level at every L (numpy val eig 0.988–0.995, test eig 0.868–0.885, test ham 1.000; parity val eig 0.986–0.991, test ham 0.998–1.000). The closed form holds to ≤ 6.5e-13 at every L. Scores: P1 holds (numpy beta in {0, pi/2} for 100% of vectors at every L, A0 > 0 for 0.49–0.50; any single A site 0.4767 = baseline; A0 + B0 + B1 0.985–0.991 vs all sites 0.986–0.992). P2 holds (the top two sites are A_{L/2} and B_{L/2+1} at L = 70, 90, 110: B36/A35, A45/B46, B56/A55; weight within ±1 cell of cell L/2 0.58 / 0.67 / 0.64 vs uniform 0.09 / 0.07 / 0.06; near cell 0 only 0.06–0.07; top-6 share 0.63–0.72). Note: as at L = 50 the antipodal copy dominates the anchor cell itself; P2 only claimed weight in both neighbourhoods, and the preference for L/2 over 0 is not explained. P3 holds (L = 51: 0.65 of the weight within ±1 cell of cell 0, 0.03 near cells 25–26; top sites A0 0.278, B0 0.151, B1 0.134, i.e. exactly the three-site mechanism). P4 partly fails: A0 is the top parity-gauge site at every L (0.38–0.40), and alone gives 0.789 / 0.789 / 0.788 at L = 70 / 90 / 110 (0.789 at 50), but 0.723 at L = 51: not independent of L for odd L (unexplained; the odd chain has no k = pi state and no antipodal translation). P5 holds: mean (A0, Am) accuracy 0.94–0.96 for gcd 1 and 0.972–0.973 for gcd 2; gcd >= 5 classes 0.73–0.84, all <= 0.85; L = 70: gcd 5 0.752, 7 0.741, 35 0.734; L = 90: 5 0.758, 9 0.736, 15 0.729, 45 0.736; L = 110: 5 0.758, 11 0.736, 55 0.734; L = 51: 17 0.724. gcd 3 (0.792 at L = 51, 0.794 at L = 90) is lower than predicted ("intermediate"): at the low level, not between. Not predicted: even multiples of a blind divisor recover partly (gcd 6, 10, 14, 18, 22, 30: 0.79–0.84). P6 holds: the top 8 secondary parity peaks at every L are partners with pair accuracy 0.94–0.99 (72nd–100th percentile), all gcd 1 (L = 51) or 2; none at a blind partner. Not predicted: the second peak is A_{-2} at every L except 50 (where it is A_12, the best partner); the best partner (A12/50, A25/51, A_{-18}/70, A22/90, A_{-28}/110, pair accuracy 0.976–0.987, roughly m ~ L/4) appears as the 3rd–5th peak. Reading: the mechanism predicts which sites can carry weight (the anchor or inversion centre, the antipodal copy for even L, non-aliasing partners) at sizes it was not fitted to; it does not predict the ranking among near-equal partners.


## E7a

E7a weak-disorder gauge test, predictions registered before generating any data (2026-11-25). Why disorder rather than open chains: it keeps the periodic chain and changes one thing (the k/−k degeneracy), its strength is tunable, it allows a consistent vs inconsistent control (one shared pattern vs a new pattern per Hamiltonian), and its labels stay exact (chiral bond disorder: W = 1 iff mean ln|t2_n| > mean ln|t1_n|). Setup: SSH-1, 50 cells, periodic, 81 × 81 grid; bond disorder t_n = t + delta U(−1/2, 1/2) on every t1 and t2 bond (`sshgauge/models.py`; `scripts/generate_dataset.py --disorder ...`); X features, paper protocol, 100 rounds. Datasets: (a) fixed pattern (seed 0), delta = 1e-3, numpy; (b) the same with evr; (c) the same pattern translated by 7 cells (`--disorder-roll 7`), numpy; (d) fresh pattern per Hamiltonian, delta = 1e-3, numpy; (e) fixed pattern, delta = 1e-4, numpy; (f) (a) with random signs (`derive_gauge.py random_sign --seed 0`). At delta = 1e-3 the smallest eigenvalue spacing is 5e-7 (median of the per-Hamiltonian minimum 8.5e-6; 1e-4: 5e-8; 1e-5 would fall below the 1e-8 degeneracy tolerance of gauges.py for 2% of Hamiltonians, so it is not used). Labels equal the clean ones except at a few points next to the origin, where all hoppings are of order delta. Clean baselines (50 cells, X, 100 rounds): top-6 share numpy 0.65, ev 0.58, evr 0.60, parity 0.82, random rotation 0.08; per-eigenvector val accuracy numpy 0.989, random rotation 0.912, consistent gauges 0.945–0.989; cosine similarity of signatures numpy vs ev 0.65, numpy vs evr 0.73, numpy vs numpy with random signs 0.67, numpy vs its 7-cell shift rolled back 0.9999. Predictions: D1 (fresh pattern = inconsistent gauge): (d) is flat like random rotation: top-6 share <= 0.15, per-eigenvector val accuracy within 0.03 of 0.912, per-Hamiltonian val >= 0.99 (first-order theory: a random pattern gives each pair a uniformly random beta). D2 (fixed pattern = consistent gauge, tests H4): two outcomes registered. H4 predicts (a) sparse, top-6 share >= 0.4, per-eigenvector val >= 0.95. The alternative ("sparsity needs a local gauge": a k-independent anchor or inversion centre; the disorder's beta(k) follows the pattern's Fourier phases at 2k and is not of the form −kc + const) predicts a broad signature (top-6 share <= 0.2) with per-eigenvector accuracy between random rotation and the clean gauges. Either way the solver's anchoring is gone: weight within ±1 cell of cells 0 and 25 <= 0.3 (clean numpy 0.65), and per-Hamiltonian val >= 0.99. D3 (the peaks follow the disorder, not the solver): the signature of (c) equals that of (a) translated by 7 cells, cosine >= 0.9 (clean numpy does not move when the Hamiltonian is translated, since it is translation invariant). D4 (solver independence): (b) vs (a) cosine >= 0.9 (clean numpy vs evr 0.73): the eigenvectors agree up to sign and ~1e-10. D5 (signs no longer matter): (f) vs (a) cosine >= 0.9 (clean: 0.67; the clean sign sensitivity comes from the 0 / L/2 equivalence, which disorder breaks). D6 (weak-disorder limit): (e) vs (a) cosine >= 0.9: to first order the basis depends on the pattern, not on delta. Also checked, not a prediction: the first-order beta(k) from V restricted to each clean pair against the measured eigenvectors.

E7a results (2026-11-25; `results/e7/`, X, 100 rounds each). Datasets: 158 NaN labels (160 at 1e-4); no label differs from the clean chain; 3 points (1 at 1e-4) are labelled only because of disorder (the origin and its neighbours); the only splittings below 1e-8 are the origin's zero-energy pair and, in the fresh set, two flat-band points. Accuracies: per-Hamiltonian val 1.000 except fresh 0.990; per-eigenvector val fixed 0.994–0.998, fresh 0.925. Scores: D1 fails on flatness (fresh top-6 share 0.48 vs <= 0.15; peaks B26, A25, B24), holds on accuracy (per-eigenvector val 0.925, within 0.03 of 0.912; per-Hamiltonian val 0.990). D2: neither registered outcome. numpy (a): top-6 0.31, weight near cells 0/25 0.32 (bound 0.3), peaks A25, B26, B24. Sign-neutral versions (evr (b), random signs (f)): top-6 0.19, near 0/25 0.09, per-eigenvector val 0.994: broad, as the "local gauge" alternative predicted, but more accurate than every clean gauge, which neither outcome predicted; H4 ("any consistent gauge is sparse") fails. D3 fails: (c) vs (a) rolled by 7 cells 0.33, unrolled 0.93: the numpy signature does not move with the pattern. D4 fails (evr vs numpy 0.55). D5 fails (random signs vs numpy 0.55). D6 holds (1e-4 vs 1e-3: 0.98). Cause, found after the runs: numpy's signs are not random. Per-site sign bias (fraction positive minus negative over 800 Hamiltonians' eigenvectors) is largest at the middle of the chain in every numpy dataset: clean L = 50 B24 0.10, B26 0.10; L = 70 B34 0.09, B36 0.08; L = 90 B44 0.10, B46 0.08; L = 51 A25 0.30, A26 0.30; disordered fixed A25 −0.25, B26 0.15, B24 0.15; fresh B26 0.15, B24 0.13. evr has no comparable cluster (max |bias| 0.05–0.07, scattered over the chain). Likely origin (not yet checked in the LAPACK source): numpy's eigh is LAPACK's divide and conquer (syevd), which first tridiagonalizes starting from site A_0 (a Lanczos-like basis whose j-th vector lies about j/2 cells from A_0 on both sides), then splits the tridiagonal matrix in half; the split index N/2 corresponds to the sites farthest from A_0, i.e. cell L/2, and the merge step's sign convention would then be tied to those sites. Consequences. (i) In disordered chains the numpy signature reports the solver's sign convention at cell L/2, not the disorder. (ii) With signs neutralized, the disorder-fixed signature is reproducible across solvers and sign draws (b vs f cosine 0.91; top cells 3–4, 16, 28–29, 41), i.e. set by the pattern, and broad. (iii) The clean antipodal mechanism survives: at L = 51 numpy has the strongest mid-chain bias (0.30) but no peak there (0.03 of the weight), so the sign bias alone does not create a peak; it needs the antipodal equivalence of even L. It may explain the unexplained preference for cell L/2 over cell 0 at even L (cell 0's sign is random, A0 > 0 for 0.49; cell L/2's is biased); not tested. (iv) The paper's statement "effectively random signs" for numpy is wrong away from the anchor cell and needs correcting. Post hoc prediction D3' (registered 2026-11-25 after seeing the E7a results, before the run): with random signs, the signature of the 7-cell-translated pattern equals the sign-neutral fixed-pattern signature translated by 7 cells: cosine(roll(f, 14 sites), (g)) >= 0.85, where (g) = roll7 dataset with random signs (seed 0) (cosine of the same comparison without rolling expected well below, since (f)'s weight is not translation symmetric). Also to check: the syevd split explanation (eigh on a matrix with permuted site order, which should move the biased sites).

E7a follow-ups (2026-11-25). D3' holds: with random signs, the 7-cell-translated pattern's signature equals the fixed-pattern signature translated by 7 cells, cosine 0.994 (unrolled 0.61; best of all 50 shifts; per-eigenvector val 0.994, top-6 share 0.20). The signature with neutral signs is therefore set by the disorder pattern and moves with it. It is also antipodally symmetric (f vs f shifted by 25 cells 0.91, by 10 cells 0.63; second-best shift in the D3' scan is 7 + 25). Explanation: to first order in delta the basis of each k/−k pair depends on the pattern only through its Fourier components at 2k, which are unchanged by a translation of L/2 cells (2k L/2 = 2 pi q), so a pattern and its L/2 translate give the same eigenvectors and signature(pattern) = signature translated by L/2 (expected to degrade at higher order; not checked). Sign-bias origin confirmed by renumbering (400 disordered Hamiltonians, fixed pattern, delta = 1e-3): with the numbering starting at physical A0 numpy's biased sites are A25 (−0.23), B24, B26 (0.14); starting at A10 they move to B34, A35, B36 (0.14–0.16), the antipode of cell 10. scipy evd (also LAPACK syevd, divide and conquer) gives identical numbers; scipy ev (QR) shows no bias (|bias| <= 0.02); evr a weak scattered one (<= 0.07). So the bias is a property of the divide-and-conquer driver, tied to the site farthest from the first site in the numbering (consistent with the tridiagonal split; LAPACK source not read). Revised reading of E7a: the published numpy signature and the disorder results both carry a solver-numbering artefact at cell L/2; for solver-independent statements use neutral signs (random_sign) or a non-D&C driver.


## T3

T3 rerun with the ray split (2026-11-25; `results/t3/ssh1_L{50,51,70,90,110}_periodic_numpy_g81/`, old values in `results/t3/legacy_pointsplit/`). Probe accuracies drop, the structure stays. Parity gauge, A0 alone: 0.654 / 0.638 / 0.656 / 0.657 / 0.659 at L = 50 / 51 / 70 / 90 / 110 (old 0.789 / 0.723 / 0.789 / 0.789 / 0.788): the odd-L shortfall shrinks from 0.07 to 0.02, so the P4 "failure" at L = 51 was mostly the leak; on the clean protocol A0 alone is L-independent within 0.02 (P4's registered value 0.79 was itself leak-inflated). Pairs (A0, Am) by gcd(m, L): gcd 1 0.89–0.93, gcd 2 0.95–0.96, gcd 3 0.74–0.75, gcd >= 5 0.62–0.70 (old 0.94–0.96 / 0.97 / 0.79 / 0.72–0.84): same ordering and blind divisors (P5 holds; its >= 0.93 bar for gcd 1 is now missed at L = 70–110, 0.89–0.91). Best partners still A12 (50), A25/B26 (51), A17/A52 (70), A22/A67 (90), A27/A82 (110). All sites 0.978–0.990. numpy gauge: beta in {0, pi/2} for 100% (P1 holds); single A sites 0.48–0.49 (baseline), single B sites 0.45–0.57 (old 0.60–0.74); A0 + B0 + B1 0.984–0.993 vs all sites 0.986–0.994 (unchanged). Single-site probes were inflated most, as expected for memorization (one site's value often identifies the ray). DST_O synthetic check (ray split): visible W = 1 accuracy parity 0.966, numpy-like 0.792, random 0.632; val ham 1.0 / 0.791 / 0.487 (old 0.986 / 0.739 / 0.477): conclusions unchanged. Measured signatures are missing from these JSON files until the reruns finish; rerun `experiments/t3_mechanism.py` then.


## E4

E4 predictions, registered 2026-11-25 before any ray-split results exist. Observation (T4): every SSH-1 eigenvector with k != 0, pi determines W on its own: h(k) = t1 + t2 e^{ik} = |h| e^{i phi} gives t2/t1 = sin(phi) / sin(k − phi), and W = 1 iff |t2/t1| > 1. So the vote need not integrate a winding; it can be a majority of individually sufficient, noisy estimates. Two tests, on the test set (rays nearest the boundary), with x = ln|t2/t1|. E4-P1 (discriminates H2 from the local picture): fit the mean vote for W = 1 as v(x) = 1 / (1 + exp(−(x − x0)/w)) for L = 50, 51, 70, 90, 110 (numpy and parity gauges, X, ray split). H2 (votes compute the discretized winding, whose transition on L k points has width ~1/L): w(110)/w(50) ≈ 0.45. Local picture (v = mean over k of per-eigenvector accuracies, L-independent as L grows): w(110)/w(50) in [0.75, 1.33]. E4-P2 (tests the local picture): per-eigenvector test accuracy resolved by |k| (k from the eigenvalue, |E| = |h(k)|) is highest near the k where the gap closes (k = pi for t1 t2 > 0, k = 0 for t1 t2 < 0) and lowest at the opposite end, because at the boundary d phi / dx = (1/2) tan(k/2) (t1 t2 > 0): accuracy in the quarter of |k| nearest the gap closing exceeds that in the farthest quarter by >= 0.10 in both sign sectors; the k = 0 and pi eigenvectors (no information, phi in {0, pi}) are within 0.1 of 0.5. Script: experiments/e4_votes.py (to be written; P2 trains its own trees with the ray split).

E4-P2 results (2026-11-25; `experiments/e4_votes.py --only p2 --rounds 20`, ray split, 50 cells, X; `results/e4/<dataset>/p2.json`). Per-eigenvector test accuracy by |k|, quarter nearest the gap closing vs farthest quarter (sector t1 t2 > 0 / < 0): numpy 0.664 / 0.661 vs 0.819 / 0.819; random signs 0.742 / 0.731 vs 0.788 / 0.786; parity cell 0 0.662 / 0.660 vs 0.847 / 0.847; evr 0.785 / 0.793 vs 0.693 / 0.695. P2 fails: in three of four gauges the eigenvectors far from the gap closing are the more accurate, and in evr the near ones win by 0.09–0.10, just short of the registered 0.10. The k-profile of accuracy is gauge-dependent, like the signature; the sensitivity argument d phi/dx = (1/2) tan(k/2) does not describe what the trees use. k = 0, pi: 0.50 in the random-sign and parity gauges (as predicted); numpy 1.000 at k = 0 for t1 t2 > 0 and at k = pi for t1 t2 < 0, evr 0.66 at k = 0 for t1 t2 > 0. Cause: the solver's sign for these nondegenerate states follows W across the boundary (numpy: the sign at any B site of the +E, k = 0 state predicts W perfectly over the test set in the t1 t2 > 0 sector; evr 0.78; the sign at A0 carries nothing, 0.50), although the states themselves are identical on both sides. Size of this sign leak: overall test eig numpy 0.750 vs random signs 0.739; without the k = 0, pi states 0.750 vs 0.749, so it adds about 0.01. Overall test eig (20 rounds): numpy 0.750, random signs 0.739, parity 0.745, evr 0.723. E4-P1 (the test that discriminates H2) waits for the ray-split reruns.

E4-P1 result (2026-11-26; `experiments/e4_votes.py --only p1`, `results/e4/lattice_sizes/p1.json`). Logistic width of the mean vote for W = 1 vs x = ln|t2/t1| over the test rays: numpy 0.090 / 0.095 / 0.087 / 0.086 / 0.084 at L = 50 / 51 / 70 / 90 / 110, parity 0.095 / 0.091 / 0.093 / 0.092 / 0.088; w(110)/w(50) = 0.927 (numpy), 0.923 (parity), inside the local-picture range [0.75, 1.33], far from H2's 0.45. Mean |deviation from the exact label| over the test rays: votes 0.255 → 0.244 (numpy), 0.268 → 0.263 (parity) from L = 50 to 110 (ratio 0.96–0.98), discretized winding on L points 0.066 → 0.007 (ratio 0.11). H2 fails: the vote is an average of independent per-eigenvector estimates, not a discretized Brillouin-zone integral; ensembling as BZ sampling (T4) holds only in the trivial sense that more k points give more votes. (A first version of the reference fitted the clipped discretized winding, which overshoots near the boundary, −0.39 / 1.39 at x = ±0.025 for L = 50; clipping made it a step; replaced by the mean deviation.)


## E7b

E7b moderate and strong disorder, predictions registered 2026-11-30 before generating any data. Setup: SSH-1, 50 cells, periodic, 81 × 81 grid, chiral bond disorder t_n = t + delta U(−1/2, 1/2) on every bond, a fresh pattern per Hamiltonian (default_rng([0, i])), delta = 0.3, 1, 2, 4; random signs (`derive_gauge.py random_sign --seed 0`) to remove the solver's sign leak; X features, paper protocol with the ray split and a disorder-aware test set (`--test-rule margin`: the rays with the smallest |Lambda|, Lambda = mean ln|t2_n| − mean ln|t1_n|; identical to relgap without disorder). Clean reference: `ssh1_L50_periodic_numpy_g81__random_sign_seed0` (val eig 0.960, val ham 0.984, test ham 0.988, top-6 0.62). Labels: W = 1 iff Lambda > 0, equal on a periodic ring to the winding of det D(theta) with a twisted boundary bond (`models.twisted_winding`, an independent check; agreed on 50/50 Hamiltonians of a 10-cell test grid at delta = 2). Computed before generation (deterministic from the seeds, not predictions): labels changed against the clean chain 0 / 4 / 120 / 440 points at delta = 0.1 / 0.3 / 1 / 2 (0 / 0.1 / 1.9 / 6.9%), at small |t| near the clean boundary (median |t| 0.57–0.68). Predictions: R1 (signature, a clean retest of D1 without numpy's signs): flat at every delta, top-6 share <= 0.15. R2 (accuracy): per-eigenvector validation accuracy decreases monotonically with delta (0.3 > 1 > 2 > 4); per-Hamiltonian validation accuracy >= 0.90 for delta <= 2 (the vote averages independent estimates, E4); no prediction for delta = 4. R3 (localization): the median participation ratio PR = 1/(N sum |psi|^4) decreases with delta; for delta >= 2 more extended eigenvectors are classified better, Spearman(PR, correct) > 0 on validation (a localized state samples only local hoppings, whose log-ratio scatters around the global Lambda). R4 (clean-trained tree on disordered chains; exploratory, two outcomes registered, no preferred one): on the Hamiltonians whose label the disorder changed (delta = 1, 2, 4), the clean-trained ensemble agrees with the disordered label in > 70% (it reads the invariant of the actual chain) or with the clean label in > 70% (it reads the bare (t1, t2)); anything in between is reported as mixed. Scripts: `experiments/e0_reproduce.py --test-rule margin` (accuracies, signatures; results/e7) and `experiments/e7b_disorder.py` (labels, localization, cross; results/e7b).

E7b results (2026-11-30; protocol runs `results/e7/<dataset>/X_margin/`, 100 rounds; `results/e7b/<dataset>/{labels,localize,cross}.json`, 10 rounds). delta = 0.3 / 1 / 2 / 4. Labels: changed 4 / 120 / 440 / 1424 points (0.1 / 1.9 / 6.9 / 22.3%); twisted-boundary winding agrees with Lambda > 0 on 200/200 sampled Hamiltonians at every delta. Test sets (margin): |Lambda| <= 0.112 / 0.033 / 0.020 / 0.011, baselines 0.577 / 0.558 / 0.533 / 0.521. R1 holds: top-6 share 0.072 / 0.064 / 0.064 / 0.063 (uniform over 100 sites: 0.06; clean random signs 0.62), flat at every delta, top sites scattered. R2 fails in part: per-eigenvector validation 0.741 / 0.649 / 0.579 / 0.517 (± 0.05 / 0.03 / 0.01 / 0.002), monotone as predicted; per-Hamiltonian validation 0.983 / 0.890 / 0.824 / 0.605 (± 0.03 / 0.05 / 0.03 / 0.02), >= 0.90 only at delta = 0.3 (fails at 1, narrowly, and at 2). Test: eig 0.590 / 0.583 / 0.547 / 0.511, ham 0.779 / 0.740 / 0.705 / 0.571. Already at delta = 0.3, where only 4 labels change, per-eigenvector validation falls from 0.960 (clean, random signs) to 0.741: the loss is in the eigenvectors, not the labels. R3 fails in part: median PR 0.290 / 0.069 / 0.046 / 0.038 decreases as predicted (clean standing wave 2/3), but Spearman(PR, correct) is 0.045 / −0.115 / −0.023 / 0.001, not > 0 at delta >= 2; at delta = 1 the more localized quartile is classified better (0.70 vs 0.56 for the most extended), the opposite of the registered mechanism. R4: mixed at every delta; on the changed labels the clean-trained ensemble agrees with the disordered label 0.55 / 0.52 / 0.50 (clean label 0.45 / 0.48 / 0.50) at delta = 1 / 2 / 4, and overall 0.760 / 0.552 / 0.504 / 0.500, so what the trees learn on clean chains does not transfer beyond weak disorder, to either invariant. Reading: per-eigenvector information about W needs a well-defined k (the clean mechanism reads phi(k) from a standing wave); disorder removes it long before it changes the labels or localizes the states strongly, and no gauge-independent sparse signature appears in its place.


## E9

E9 gauge-invariant input: the ground-state projector. Predictions registered 2026-11-30 before any classifier was trained on it. Motivation (after E7b): a site-resolved signature can describe topology only if the input is gauge-invariant from the start; a single eigenvector is not (clean: beta and sign; disorder fixes the basis but destroys k). The projector onto the occupied band, P = sum over E < 0 of |psi><psi|, does not depend on the basis within any degenerate subspace, so every gauge of E1/E2 and every solver gives the same P; it is the object the Zak phase, the Wannier centres and the local chiral marker are built from. Setup: features "P" = the A–B block P(A_n, B_m), n, m = 0..L−1 (2500 real numbers at 50 cells; the AA and BB blocks equal I/2 exactly by chiral symmetry and are dropped), one input per Hamiltonian (no eigenvector vote: per-input = per-Hamiltonian accuracy), computed from the stored eigenvectors; the paper's tree and protocol otherwise (train fraction 0.1 of the pool, 100 rounds, ray split; test rule relgap for the clean chain, margin for disorder). Datasets: clean `ssh1_L50_periodic_numpy_g81` (+ evr and random rotation as checks); E7b fresh-pattern sets delta = 0.3, 1, 2, 4 (random signs; P does not depend on them). The signature is reported as a map over (cell n, range r = (m − n) mod L) and its two marginals. Computed before training (properties of the inputs, not predictions): clean chain, all 6400 gapped grid points: max |P_AA − I/2| = 2e-15; P(A_n, B_{n+r}) independent of n (spread 5e-16), and depends only on the ray; W = 1 exactly iff |P(A_n, B_{n+1})| (intercell bond) > |P(A_n, B_n)| (intracell bond), 6400/6400, flat-band rays included (swapping t1 and t2 maps one onto the other; at the boundary both equal 1/pi; mean |P| by range 0.293, 0.293 at r = 0, 1, then 0.060, 0.026, 0.014 at r = 2, 3, 4 and the same at r = −1, −2, −3). That is, W says on which bond the occupied band's Wannier centre sits, given the choice of unit cell, which is the same origin dependence as the Zak phase. Disordered sets (1500 random grid points each; delta = 0.3 / 1 / 2 / 4): the rule at one fixed cell (n = 0) gives 0.987 / 0.938 / 0.832 / 0.687; summing |P| over all 50 cells, 1.000 / 0.993 / 0.975 / 0.897; comparing mean ln|P|, 1.000 / 0.997 / 0.987 / 0.927. Predictions: P1 (accuracy, clean): validation >= 0.99, including the flat-band rays (t1 = 0, t2 = 0), which the X ensemble cannot classify (val ham 0.984 is exactly one such ray); near-boundary test >= 0.95. P2 (signature, clean): >= 0.6 of the importance on the intracell and intercell bonds (r = 0, 1: 100 of 2500 features, 4%); flat in position, no cell's share > 0.06 (uniform 0.02), because all cells are equivalent and the tree breaks ties at random; the result is a range-resolved, position-free signature, the opposite of the paper's position-resolved one. P3 (gauge invariance; a check): P from numpy, evr and random rotation agrees to 1e-10 and the signatures have cosine >= 0.99. P4 (accuracy, disorder): validation above the X ensemble of E7b (0.983 / 0.890 / 0.824 / 0.605) at delta = 1, 2, 4 by >= 0.05, and >= the one-cell rule minus 0.05 (0.89 / 0.78 / 0.64 at delta = 1 / 2 / 4); no prediction against the summed rules (a single tree can compare only a few cells). P5 (signature, disorder): at every delta >= 0.6 of the importance on r = 0, 1 and flat in position (no cell > 0.06; a fresh pattern per Hamiltonian makes the cells statistically equivalent). Falsified as a whole if the clean-chain signature puts < 0.3 on r = 0, 1, i.e. the tree finds the information mainly at longer range. Script: `experiments/e9_projector.py` (to be written; adds the "P" feature set to `sshgauge/features.py`).

E9 H control, registered 2026-11-30 (same day, before any training). Reason: P = (1 − sign H)/2 is a deterministic function of H, so a success of P may only mean that a gauge-invariant function of H works. Control: features "H" = the 2L signed bond amplitudes (t1_n on A_n–B_n, t2_n on A_n–B_{n+1}; 100 features at 50 cells), one input per Hamiltonian, same tree and protocol. The label itself is a function of these features (W = 1 iff mean ln|t2_n| > mean ln|t1_n|), but not one a single tree can compute. Computed before training (same 1500 random grid points per set as for P; delta = 0.3 / 1 / 2 / 4): one-cell rule |t2_0| > |t1_0|: 0.951 / 0.851 / 0.745 / 0.608 (P at one cell: 0.987 / 0.938 / 0.832 / 0.687); summed rule sum|t2_n| > sum|t1_n|: 1.000 / 0.985 / 0.961 / 0.852 (P summed 1.000 / 0.993 / 0.975 / 0.897). So already at the input level one element of P carries more about W than one bond of H: P's elements average the disorder over their range. Prediction P6: clean chain, H and P are equal within 0.01 in validation and in near-boundary test accuracy (both inputs are exactly decided by one comparison of two features); with disorder, P beats H in validation accuracy by >= 0.03 at delta = 2 and 4. If P6 fails on the disordered side, E9 shows only that gauge-invariant inputs work, not that the projector adds anything; the paper then reports P and H together as gauge-invariant references, without the Wannier-centre claim about the trees.

E9 addendum P7, registered 2026-12-02 after scoring E3b and before any E9 training; P1–P6 are left as registered. Reason: E3b showed a tree failing near the boundary (two parity amplitudes, test 0.73) where one comparison of its two inputs is exact (1.000), because the near-boundary test points lie in a region of the plane the training rays do not reach. P1's clean test clause (>= 0.95) rests on the same kind of comparison, |P(A_n, B_{n+1})| > |P(A_n, B_n)|. Computed before training (clean numpy, rounds 0–19 of the E0 splits; inputs only): d = |P(A_0, B_1)| − |P(A_0, B_0)| decides W on all pool and test points; on the near-boundary test set (1008 points) |d| is 0.044–0.169 (median 0.112), while every round's training rays have |d| >= 0.170 (closest training values on either side, e.g. −0.170 / +0.174); a midpoint threshold on d (what a one-feature tree learns) therefore misclassifies no test point in any of the 20 rounds. So the information and the threshold are both available, but the whole test set lies inside a band around the diagonals |P(A_0, B_0)| = |P(A_0, B_1)| that the training rays leave empty. Prediction P7 (competing with P1's test clause; E3b's extrapolation mechanism): trees on the signed amplitudes (P(A_0, B_0), P(A_0, B_1)) alone reach validation >= 0.99 and near-boundary test <= 0.90; trees on the full P (2500 features) also fall below P1's 0.95 on the test set; a tree on d alone gets 1.000 on the test set (computed above, a check). If P7 holds, the clean-chain advantage of a gauge-invariant input is in validation and the flat-band rays, not near the boundary; the failure near the boundary is that of axis-aligned splits, whatever the input.

E9 results (2026-12-02; `experiments/e9_projector.py`, `results/e9/<dataset>/{rules,P,H,pair}.json`, `results/e9/compare.json`; 100 rounds; one input per Hamiltonian, so accuracies are per Hamiltonian; val = away from the boundary, test = near-boundary (relgap clean, margin disorder)). A 3-round smoke test (clean, delta = 2) was run before the full run and showed the clean P7 and P6 outcomes in advance. Input-level rules (pool / test): clean, every rule 1.000 / 1.000; disorder delta = 0.3 / 1 / 2 / 4, pool: P one cell 0.998 / 0.959 / 0.857 / 0.674, P summed 1.000 / 0.999 / 0.984 / 0.910, P mean log 1.000 / 0.999 / 0.992 / 0.947, H one cell 0.985 / 0.883 / 0.759 / 0.603, H summed 1.000 / 0.997 / 0.975 / 0.878, H mean log (the label) 1.000. Trees, val / test: P clean 1.000 / 1.000 (numpy, evr, random rotation identical); H clean 0.973 ± 0.009 / 0.668 ± 0.024; P disorder 0.997 / 0.887, 0.960 / 0.822, 0.882 / 0.761, 0.697 / 0.641; H disorder 0.935 / 0.645, 0.861 / 0.687, 0.770 / 0.658, 0.650 / 0.589. P1 holds: val 1.000 including the flat-band rays (1.000 in every round with one in validation), test 1.000. P2 holds: share on r = 0, 1 1.000 (0.48 / 0.52), largest cell share 0.037 (uniform 0.02); the trees have 3 leaves (two splits on one P(A_n, B_n) or P(A_n, B_{n+1}), the cell chosen at random). P3 holds on every gapped point: max |P_numpy − P_evr| 5e-14, |P_numpy − P_rotation| 6e-16, signatures identical (cosine 1.000); the differences of 1e-3 and 0.019 reported by the script come from the gapless points (zero modes, occupied subspace undefined; excluded from training). P4 holds: P minus E7b's X ensemble (val ham 0.983 / 0.890 / 0.824 / 0.605) is +0.014 / +0.070 / +0.058 / +0.092 (>= 0.05 at delta = 1, 2, 4), and P is above the one-cell bound (0.89 / 0.78 / 0.64). P5 holds for delta <= 2 and fails at 4: share on r = 0, 1 1.00 / 0.89 / 0.68 / 0.26 (>= 0.6), position flat throughout (largest cell 0.040 / 0.049 / 0.035 / 0.029 <= 0.06). The falsifier (clean share < 0.3) does not trigger. P6 fails on the clean side (H val 0.973, test 0.668 against P 1.000 / 1.000) and holds on the disordered side (P − H val +0.112 at delta = 2, +0.047 at 4; also +0.06 / +0.10 at 0.3 / 1): by the registered criterion the Wannier-centre reading of P stands. P7 fails: two-element trees val 1.000, test 1.000; full P test 1.000; the tree on d 1.000 (check). Why P7 failed: on the clean chain P depends only on the ray, so (P(A_0, B_0), P(A_0, B_1)) lies on one curve, along which |P(A_0, B_0)| alone is monotone in the ray angle; a threshold between training values on a one-parameter family extrapolates correctly into the unsampled band. E3b's two-site plane has crossing curves of opposite label, so its mechanism did not carry over. H fails near the boundary for the E3b reason: (t1_n, t2_n) keep the overall scale, so the data fill a 2-D region where the boundary |t2| = |t1| is a diagonal, which axis-aligned splits approximate by a staircase built away from it. With disorder, trees on P remain below the summed rules (e.g. test 0.761 vs pool-rule 0.984 at delta = 2): with 3–33 leaves they read one or a few bonds and cannot sum over cells. Reading: a gauge-invariant input removes the signature's dependence on the gauge (P3) and gives the predicted range-resolved, position-free signature (P2, P5), and it beats eigenvector ensembling under disorder (P4); whether trees generalize to the boundary is decided by the shape of the label boundary on the data's manifold, not by gauge invariance (P vs H, clean).


## E11

E11 manifold checks, predictions registered 2026-12-02 before any estimator was run or any code written. Purpose: test the bundle framing (paper Sec. II C) (base = physics, fibre = gauge, consistent gauge = section) instead of using it only as a reading. Two parts.


## E11a

E11a intrinsic dimension. Inputs: SSH-1, 50 cells, periodic, 81 × 81 grid. Eigenvector sets per wavenumber: for each eigenvector, |k| from the gauge-invariant c = cos k (features.bilinear_invariants), q = round(arccos(c) L / 2 pi), band = sign(E); one point cloud per (q, band), both members of a ±k pair pooled; gapless points and flat-band rays (t1 t2 = 0, every k degenerate) excluded; exact duplicates (Hamiltonians on one ray in a consistent gauge give the same eigenvectors) removed after rounding to 1e-8. Gauges: numpy, random signs (seed 0), parity about cell 0, random rotation (seed 0). Projector inputs: P (E9 features) and H (bond amplitudes), clean, one point per Hamiltonian (P deduplicated by ray); disordered sets delta = 0.3, 1, 2, 4 (E7b, fresh pattern, random signs): P, H, and eigenvectors by energy index (n = 10, 25, 40 of the 50 negative-energy states; no k without disorder). Estimators (fixed now): TwoNN (Facco et al., Sci. Rep. 7, 12140 (2017); mu = r2 / r1, linear fit of −ln(1 − F(mu)) against ln mu through the origin, the largest 10% of mu discarded) as the primary estimator; Levina–Bickel MLE (NIPS 2004) with the MacKay–Ghahramani average of inverse estimates over k = 10..20 neighbours as the secondary; Euclidean distances in float64 (sklearn NearestNeighbors). Exception: H on the clean chain is a regular grid, where nearest-neighbour distances tie (mu = 1) and TwoNN is undefined, so for clean H the MLE is primary. Dimensions the bundle picture gives: a section is 1-D per (q, band) (the ray angle); the whole fibre is 2-D (ray angle and the rotation angle); the nondegenerate q = 0, 25 have no rotation freedom and stay 1-D in every gauge; clean P depends only on the ray (1-D); clean H on (t1, t2) (2-D); disorder adds the pattern (100 numbers per Hamiltonian). Predictions: I1 (section): numpy, random signs and parity, median over (q, band), q = 1..24, of the TwoNN estimate in [0.8, 1.3]. Risk registered with it: the solver's beta(theta) may be piecewise smooth (1-D, predicted) or scattered over the fibre from ray to ray (then about 2); the sparse numpy signature and E3b's O2 (rotation drops numpy trees to 0.66) suggest a rule, but its smoothness in theta has not been checked. Parity is a section by construction (beta = phi / 2 + j pi / 2, with discrete j and sigma that may jump, giving several 1-D branches). I2 (fibre): random rotation, median over q = 1..24 in [1.7, 2.4]; control q = 0 and 25 in [0.8, 1.3] in every gauge, random rotation included. I3 (gauge-invariant inputs, clean): P in [0.8, 1.3] (TwoNN); H in [1.7, 2.4] (MLE). I4 (disorder): at every delta, P, H and the per-index eigenvector sets have TwoNN estimates >= 3 (no monotonicity predicted: with 6400 points estimators saturate near 2 log10 n ~ 7.6 and underestimate high dimensions, and strong disorder localizes the states). Falsified as a whole if I1 and I2 both fail, i.e. if the estimates do not separate a consistent gauge from random rotation by >= 0.5 at the median.


## E11b

E11b geometry-aware classifier near the boundary (separates axis alignment from extrapolation, the two causes named in the framing). k-nearest neighbours (k = 1 and k = 15, Euclidean, uniform weights, sklearn KNeighborsClassifier) on raw inputs, same ray splits and test sets as E3b and E9, 100 rounds (20 for eigenvector inputs). Reasoning registered with the predictions: the relgap test set is a wedge of rays around the boundary, unsampled in training, and a test point on its own side of a straight boundary is closer to its own side's training edge than to the other side's; so where the label boundary is a straight line or a threshold along one curve, nearest neighbours extrapolate correctly, while trees approximate a diagonal by a staircase built away from it. Where curves of opposite label cross inside the unsampled region (E3b's two-site parity plane), the nearest training point can lie on the wrong curve, and no local method fixes that. Predictions: G1 (axis alignment): clean H, 1-NN near-boundary test accuracy >= 0.95 (tree 0.668); clean P, 1-NN test >= 0.95 (tree 1.000). G2 (extrapolation): parity plane (psi_A(0), psi_A(12)), k != 0, pi, per-eigenvector near-boundary test accuracy of 1-NN <= 0.90 (tree 0.732, analytic nearest-curve rule 1.000); validation >= 0.99. G3 (disorder, exploratory, no direction preferred): kNN on P against the E9 trees at delta = 1, 2, 4, validation and test; reported, not scored. If G1 and G2 hold, the paper states the near-boundary failures as two separable effects: axis alignment (fixed by a geometry-aware learner, H) and extrapolation across crossing class curves (not fixed, E3b). kNN is also the candidate "stronger learner" for E10, whose predictions are registered separately. Script: `experiments/e11_manifold.py` (to be written). Addendum (2026-12-02, while testing the estimators, before any E11 estimate on project data): on a synthetic 81 × 81 regular square grid the registered MLE (k = 10..20) gives 2.64, not 2 (2.21 with k = 20..50, 2.09 with k = 50..100; TwoNN and MLE on 6561 uniform random points of the square: 1.99). Clean H is exactly such a grid, linearly embedded (each (t1, t2) repeated 50 times), so its dimension is 2 by construction and I3's H clause tests only the estimator; registered as it was, it is expected to fail (about 2.6) for this reason. The script also reports the MLE with k = 50..100 for every input (not scored). I3's P clause and I1, I2, I4 are unaffected: the eigenvector and P sets are indexed by rays, whose angles are not on a lattice.


## E11

E11 results (2026-12-02; `experiments/e11_manifold.py`, `results/e11/{dimension,knn}.json`; the smoke test was run with its output hidden, so no outcome was seen before the full run). E11a, TwoNN (MLE k = 10..20) median over (q, band), q = 1..24: numpy 1.99 (1.09), random signs 1.83 (1.09), parity 2.48 (1.12, the same 2.479 at every q), random rotation 2.01 (2.00, range 1.96–2.08); clean P 2.48 (1.12; 1.02 at k = 50..100); clean H MLE 2.60 (2.08 at k = 50..100); disorder delta = 0.3 / 1 / 2 / 4, TwoNN: P 23.6 / 28.0 / 34.1 / 53.9, H 26.3 / 37.3 / 42.9 / 46.4, eigenvectors at n = 10 / 25 / 40: 9.4 / 12.6 / 10.2, 6.4 / 9.0 / 8.4, 5.3 / 7.2 / 7.5, 4.9 / 6.4 / 7.5. Scores as registered: I1 fails (TwoNN 1.83–2.48, outside [0.8, 1.3]). I2 holds for q = 1..24 (2.01); its control fails: q = 0 and 25 leave 4 distinct points per band (2 in parity), and TwoNN on them is meaningless (~1e14). The registration was wrong there: the k = 0, pi standing waves do not depend on the ray (only on its sign and the sign of t1 ± t2), so the prediction should have been 0-D, a finite set. I3 fails on both clauses: P TwoNN 2.48; H MLE 2.60 (the grid artefact declared in the addendum). I4 holds (smallest estimate 4.9 TwoNN, 3.8 MLE). The falsifier does not trigger, since I2 holds, but the registered separation (random rotation minus the largest consistent gauge, TwoNN) is −0.47, not >= 0.5. Diagnosis (a check run after the scores, on synthetic data, not registered): a circle sampled at the 3912 distinct ray angles of the gapped 81 × 81 grid, embedded in 100-D, gives TwoNN 2.480 and MLE 1.114 (1.023 at k = 50..100); the same circle at 3912 uniform random angles gives 1.051 and 1.004. The ray angles arctan(t2 / t1) on a grid are Farey-like: the gaps between neighbouring angles vary by a factor of 150, and TwoNN, which reads only the ratio of the second to the first neighbour distance, turns that spread into dimension. Every set indexed only by the ray carries this artefact (parity and P exactly; numpy and random signs, which are not exact sections, see below, in part); random rotation adds an independent uniform angle per point, which breaks the lattice structure, so its 2.0 is honest. The addendum's claim that ray-indexed sets are unaffected because they are not on a lattice was wrong. Two further observations: (a) the numpy and random-sign sets have about 8400–9200 distinct points per (q, band) against about 7800 for a section (2 per ray): the solver does not return the same eigenvector for H and cH on a ray, so its gauge is not an exact section; (b) the MLE, whose larger neighbourhoods average over the gap spread, separates sections from the fibre as the framing predicts: 1.09–1.12 against 2.00 (a separation of 0.88), with clean P 1.12 (1.02) and clean H 2.08 at k = 50..100. Reading: as registered E11a does not confirm the section / fibre picture; with the estimator matched to how the base is sampled (the MLE, which was registered as secondary), the section, fibre and P clauses come out as the framing says, and clean H does too at k = 50..100; only the q = 0, 25 control, which was wrongly predicted, does not. In the paper this is reported with the TwoNN failure and the ray-angle diagnosis, not as a confirmation.


## E11b

E11b, per-Hamiltonian (clean H, P, disordered P; 100 rounds) and per-eigenvector (parity plane; 20 rounds) accuracy, val / near-boundary test, 1-NN (15-NN): clean H 0.994 / 0.920 ± 0.030 (0.985 / 0.835 ± 0.057); clean P 1.000 / 1.000 (1.000 / 1.000); parity plane (psi_A(0), psi_A(12)), k != 0, pi, 1.000 / 0.969 ± 0.003 (1.000 / 0.966); P with disorder delta = 0.3 / 1 / 2 / 4: 1.000 / 0.995, 0.996 / 0.952, 0.961 / 0.862, 0.803 / 0.697 (15-NN 1.000 / 0.990, 0.996 / 0.948, 0.964 / 0.862, 0.820 / 0.718). G1 fails on H (test 0.920 < 0.95; tree 0.668) and holds on P. G2 fails: 1-NN reaches 0.969 near the boundary on the parity plane (tree 0.732, analytic rule 1.000), against the predicted <= 0.90; validation 1.000 holds. G3 (not scored): kNN beats the E9 trees on P at every delta, val / test differences +0.003 / +0.108, +0.036 / +0.130, +0.079 / +0.101, +0.106 / +0.056 (1-NN), and stays below the summed-P rule on the test set (P_summed, `rules.json`: 0.974 / 0.930 / 0.842 at delta = 1 / 2 / 4). Reading: the registered split into two effects (axis alignment fixable, crossing curves not) does not hold. Most of the trees' near-boundary loss is axis alignment, i.e. the staircase: a local, rotation-invariant learner recovers H from 0.67 to 0.92 and the parity plane from 0.73 to 0.97. On the parity plane the crossing curves cost only 3%, not the >= 10% predicted. The remaining 8% on H is extrapolation into the unsampled wedge. Under disorder the gap between kNN and the summed rule grows with delta while the intrinsic dimension of P grows (TwoNN 24 → 54): this is the curse of dimensionality for a local learner, against a rule that sums over cells.


## E10

E10 difficulty curves, predictions registered 2026-12-02 after E3, E9 and E11 were scored and before any E10 code or run. One check was made first, on parameters only (no training): the number of Hamiltonians per |Lambda| bin for each disorder strength (below). Purpose: turn "how hard is learning W in real space" into curves of accuracy against the distance to the boundary and the training size, and separate the limits of the learner from the information in the input. Data: SSH-1, 50 cells, periodic, 81 × 81; delta = 0 (clean) and 0.3, 1, 2, 4 (E7b, fresh pattern, random signs; the E9 datasets). Clean X uses the random-sign variant of the default dataset, so that the sign convention is the same at every delta. Distance to the boundary: Lambda = mean_n ln|t2_n| − mean_n ln|t1_n| (`models.log_ratio`; W = [Lambda > 0] exactly, clean Lambda = ln|t2 / t1|). Gapless points and points with infinite |Lambda| (a vanishing hopping, the clean flat-band rays) are excluded from training and evaluation. Bins of |Lambda|: [0, 0.05), [0.05, 0.1), [0.1, 0.2), [0.2, 0.4), [0.4, 0.8), [0.8, 1.6), [1.6, inf). Hamiltonians per bin (clean / 0.3 / 1 / 2 / 4): 160 304 560 952 1480 1600 1184; 315 290 576 967 1415 1586 1406; 329 309 549 973 1347 1684 1359; 367 371 706 1068 1357 2470 216; 705 834 1326 1958 1571 148 0. Split: no near-boundary set is held out (unlike E1–E11); each round draws a training set of whole rays (`group_split`, group = "ray", as in E9) of about f times the eligible Hamiltonians, f in {0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5} (0.1 is the paper's training size), and evaluates on all other eligible Hamiltonians; 10 rounds per cell, round r using the same rays for every input and learner. Inputs and learners: X (the 100 amplitudes) and INV ((c, p, q), `features.bilinear_invariants`), per-eigenvector trees trained on every eigenvector of the training Hamiltonians, majority vote per Hamiltonian (ties count as errors); P (E9 features) and H (bond amplitudes), one input per Hamiltonian. Learners: the paper's tree (entropy, unlimited depth) on all four inputs; 1-NN (Euclidean, as in E11) on P, H and INV (on X it is too slow at f = 0.5 and is not run). Reference rules, no training: the H one-cell rule (|t2_n| > |t1_n| for one n, its accuracy averaged over n) and the summed rules P_summed and H_summed of E9, evaluated on the same Hamiltonians. Reported per (delta, input, learner, f): per-Hamiltonian accuracy per bin and overall (mean and std over rounds); the per-eigenvector accuracy for X and INV; Lambda_1/2, the lower edge of the lowest bin b such that every bin from b upward has accuracy >= 0.75 (bins with fewer than 50 evaluated Hamiltonians per round are skipped; Lambda_1/2 = inf if no bin qualifies); N_0.9 per bin, the smallest f with accuracy >= 0.9 (reported, not scored). All accuracies below are per Hamiltonian.

Predictions. D1 (clean, sample placement): at delta = 0 and f = 0.1, every input and learner has accuracy >= 0.98 in every bin with |Lambda| >= 0.2, and Lambda_1/2 <= 0.1; the P tree and P 1-NN have overall accuracy >= 0.9 already at f = 0.005 (about 30 Hamiltonians, 10 rays: one threshold along a one-parameter family), and the P tree's accuracy in the first bin (|Lambda| < 0.05) at f = 0.5 is >= 0.9 and above its value at f = 0.01. D2 (disorder makes it hard, for single eigenvectors most): at f = 0.1, Lambda_1/2 is non-decreasing in delta for every input and learner, and is >= 0.2 at delta = 4 for the X, INV and H trees; the drop in overall accuracy from delta = 0 to delta = 2 is larger for the X tree than for the P tree. D3 (trees on H read one cell): at f = 0.1 and delta = 1, 2, 4, the H tree's accuracy in every bin with >= 50 evaluated Hamiltonians lies within 0.05 of the H one-cell rule's (E9: tree val 0.861 / 0.770 / 0.650 against one-cell pool 0.883 / 0.759 / 0.603), and its overall accuracy changes by <= 0.03 between f = 0.1 and f = 0.5 (more data does not teach a tree to sum over cells). D4 (learner limit, not information limit): at delta = 2 and 4 and f = 0.5, the better of tree and 1-NN on P (on H) stays >= 0.05 below P_summed (H_summed) in overall accuracy; the summed rules use no training, so the remaining gap is a property of the learners. Falsifiers: if D3 fails at all three of delta = 1, 2, 4, the explanation of disorder hardness as one-cell reading is dropped; if D4 fails at both strengths for P, the hardness of disordered P is an information limit of the 50-cell input, not a learner limit. Script: `experiments/e10_difficulty.py`.

E10 results (2026-12-05; `results/e10/`, 10 rounds per cell, 5 h wall time; all accuracies per Hamiltonian, evaluated on every eligible Hamiltonian outside the training rays). Disclosure: while checking that the run had started, one log line was seen before scoring (clean X tree at f = 0.05: 1.0000 overall); the predictions were already registered and are unchanged. Overall accuracy at f = 0.1 / 0.5 (X tree, INV tree, INV 1-NN, P tree, P 1-NN, H tree, H 1-NN; rules H one-cell, H summed, P summed):
- clean: 1.000 / 1.000, 1.000 / 1.000, 1.000 / 1.000, 1.000 / 1.000, 1.000 / 1.000, 0.947 / 0.976, 0.974 / 0.995; rules 1.000, 1.000, 1.000.
- delta 0.3: 0.918 / 0.977, 0.992 / 0.997, 0.993 / 0.997, 0.988 / 0.992, 0.999 / 0.999, 0.907 / 0.935, 0.963 / 0.978; rules 0.951, 0.999, 1.000.
- delta 1: 0.788 / 0.946, 0.979 / 0.983, 0.977 / 0.980, 0.945 / 0.967, 0.989 / 0.990, 0.840 / 0.873, 0.936 / 0.947; rules 0.850, 0.990, 0.995.
- delta 2: 0.785 / 0.899, 0.934 / 0.943, 0.927 / 0.934, 0.861 / 0.896, 0.946 / 0.950, 0.754 / 0.787, 0.877 / 0.890; rules 0.733, 0.962, 0.975.
- delta 4: 0.571 / 0.672, 0.776 / 0.792, 0.740 / 0.751, 0.696 / 0.740, 0.786 / 0.795, 0.643 / 0.655, 0.715 / 0.723; rules 0.592, 0.868, 0.900.

Lambda_1/2 at f = 0.1 (delta = 0, 0.3, 1, 2, 4): X tree 0, 0.1, 0.8, 0.4, inf; INV tree 0, 0, 0, 0.1, 0.2; INV 1-NN 0, 0, 0.05, 0.1, 0.2; P tree 0, 0, 0.05, 0.2, 0.4; P 1-NN 0, 0, 0, 0.05, 0.2; H tree 0.1, 0.2, 0.4, 0.8, 0.4; H 1-NN 0.05, 0.05, 0.1, 0.2, 0.4.

Scores:
- **D1 fails on two clauses.**
  - Clean, f = 0.1, bins with |Lambda| >= 0.2: every input and learner is at 1.000 except the H tree (0.948 in [0.2, 0.4), then 0.983, 0.996, 0.999); H 1-NN is >= 0.982.
  - Lambda_1/2 <= 0.1 for all.
  - The P 1-NN reaches 0.942 at f = 0.005, but the P tree only 0.890 (bound 0.9).
  - The P tree's first bin at f = 0.5 is 1.000, above its f = 0.01 value (0.978), so that clause holds.
  - Reading: the clean H tree, the only clean input with a diagonal boundary in its raw coordinates (|t2_n| = |t1_n| for every n), pays for axis alignment even far from the boundary (A3). The clean P tree misses 0.9 at about 30 training Hamiltonians by 0.01.
- **D2 fails on monotonicity.** Lambda_1/2 is non-decreasing in delta for INV (tree and 1-NN), P (tree and 1-NN) and H 1-NN, but not for the X tree (0.8 at delta 1, 0.4 at delta 2) or the H tree (0.8 at delta 2, 0.4 at delta 4).
  - Both reversals come from one bin hovering at the 0.75 threshold: X tree [0.4, 0.8) 0.748 ± 0.103 at delta 1 vs 0.809 at delta 2; H tree 0.743 at delta 2 vs 0.776 at delta 4. At delta 4 the [1.6, inf) bin is also empty and [0.8, 1.6) holds only 135 Hamiltonians.
  - So Lambda_1/2 as defined is a noisy statistic at this bin width. The bin curves themselves fall with delta at fixed |Lambda| for every learner, except the H tree in [0.4, 0.8).
  - The other two clauses hold: Lambda_1/2 >= 0.2 at delta 4 for the X (inf), INV (0.2) and H (0.4) trees; from delta 0 to 2 the X tree drops 0.215 and the P tree 0.139.
- **D3 fails at all three strengths, each on one clause: the registered falsifier applies, and the explanation "disorder hardness of the H tree = one-cell reading" is dropped as stated.**
  - delta 1 and 2: the per-bin agreement with the one-cell rule holds (max |difference| 0.031 and 0.026), but overall accuracy rises by 0.033 from f = 0.1 to 0.5 (0.840 → 0.873; 0.754 → 0.787; bound 0.03).
  - delta 4: overall accuracy changes by 0.012, but the tree beats the one-cell rule by up to 0.10 in the bins with |Lambda| >= 0.2 (0.776 vs 0.679 in [0.4, 0.8)).
  - What remains (descriptive, post hoc): at delta <= 2 the H tree's accuracy curve over |Lambda| is the one-cell rule's to within 0.03; with more data it gains slowly; at delta 4 it combines more than one cell.
- **D4 holds for H at both strengths and for P at delta 4; fails for P at delta 2. The falsifier (failure at both strengths for P) does not apply.**
  - Gaps between the best learner and the summed rule at f = 0.5: P 0.025 (delta 2; 0.950 vs 0.975) and 0.105 (delta 4; 0.795 vs 0.900); H 0.072 and 0.145.
  - At delta 2 the P 1-NN is close to the information in P; at delta 4 both inputs show a learner limit.

Also seen (not predicted):
- The near-boundary loss vanishes on clean data for every input except H once f >= 0.05 (no held-out boundary set here; E11's near-boundary losses were for a held-out band of rays).
- At delta 0.3 the X tree's farthest bin [1.6, inf) drops to 0.917 ± 0.109: some rounds miss the rays near the axes.
- N_0.9 (clean P tree) is 0.005–0.01 in every bin.


## E3

E3 what a single eigenvector's tree uses (main question Q1), predictions registered 2026-11-30 before any training; to be run before E9. Theory: for a standing wave psi_A(n) = r cos(kn + beta), psi_B(n) = eps r cos(kn + beta − phi) the lattice sums c = sum psi_A(n) psi_A(n+1) / N_A = cos k, p = sum psi_A(n) psi_B(n) / N_A = eps cos phi and q = sum psi_A(n) psi_B(n+1) / N_A = eps cos(k − phi) (N_A = sum psi_A(n)^2) do not depend on beta or on the sign, so they are invariant under every gauge of E1/E2 (rotation within each ±k pair, signs, translations); and t2 / t1 = (q − c p) / (p − c q). They are each eigenvector's contribution to the bond sums of P (E9). Computed before training (2000 random gapped grid points, clean SSH-1, 50 cells): (c, p, q) agree across numpy, random rotation, parity cell 0 and evr to 1e-8 on all Hamiltonians except the flat-band rays (t1 = 0 or t2 = 0, every k degenerate; 56 of 2000); the exact rule |q − c p| > |p − c q| gives W on 1.000 of the k != 0, pi eigenvectors (0.961 of all), 0.981 overall, which is the per-eigenvector ceiling (the k = 0, pi states carry no information); the rule without k, |q| > |p| (|cos(k − phi)| > |cos phi|, the single-eigenvector version of E9's bond comparison), gives 0.981 too. Counting: a window of one cell (2 amplitudes; r = 1/sqrt(L) is fixed by normalization) leaves beta, k, phi underdetermined; two cells (4 amplitudes) determine them generically (three consecutive amplitudes also give cos k exactly: psi_A(n+1) + psi_A(n−1) = 2 cos k psi_A(n)). Reference accuracies (X, ray split, per-eigenvector validation): numpy 0.970, random signs 0.960, parity cell 0 0.962, random rotation 0.908. Feature sets: INV = (c, p, q); PQ = (p, q); WIN(w, c0) = the 2w amplitudes of cells c0 .. c0 + w − 1, w = 1, 2, 3, 5, 10, 25, c0 = 0 and 12. Gauges: random rotation (no convention), random signs (solver basis), parity about cell 0 (local convention). Paper protocol otherwise (ray split, relgap test set, 100 rounds; windows 20 rounds). Predictions: S1 (invariants suffice): trees on INV reach per-eigenvector validation >= 0.96 in every gauge, equal across gauges within 0.005; per-Hamiltonian validation and test >= 0.98. S2 (k is not needed): trees on PQ are within 0.01 of INV. S3 (two cells suffice; random rotation): window accuracy rises more from w = 1 to w = 2 than from w = 2 to w = 25; w = 1 is at least 0.10 below w = 2; at each w, c0 = 0 and c0 = 12 agree within 0.02 (no position is special without a convention). S4 (a convention makes position matter; parity about cell 0): at w = 1 the window at cell 0 beats the window at cell 12 by >= 0.05. S5 (mechanism; the decisive test of what the X trees learn): define each eigenvector's invariant margin m = | |q| − |p| | / (|q| + |p|). Within each validation Hamiltonian, the eigenvectors the X tree misclassifies sit low in the margin ranking: their mean margin percentile (among that Hamiltonian's eigenvectors, k = 0, pi excluded) is <= 0.35 in the random-rotation and random-sign gauges (0.5 if errors were unrelated to the invariants); two outcomes registered for the parity gauge, no preferred one: <= 0.35 (the trees approximate the same invariant whatever the convention) or > 0.40 (with a local convention the trees read gauge-fixed sites instead, consistent with E4-P2's gauge-dependent k-profile). If S5 fails in random rotation, the X trees do not track the invariants, and Q1 stays open. Script: `experiments/e3_where.py` (to be written).

E3 results (2026-12-01; `experiments/e3_where.py`, `results/e3/<dataset>/{inv,windows,margin}.json`; INV/PQ 100 rounds, windows and X 20 rounds). Exact rule on pool + test 0.981 (1.000 for k != 0, pi) in every gauge. S1 holds in part: INV per-eigenvector validation 0.977 ± 0.002 (>= 0.96), identical in the three gauges (the inputs are, apart from the flat-band rays), per-Hamiltonian validation 1.000; but per-Hamiltonian test 0.817 (predicted >= 0.98; X 0.948 random rotation, 0.989 random signs, 0.992 parity), test eig 0.681. Flat-band rays are now classified correctly (val ham 1.000 against 0.984 for X): on them every eigenvector, however rotated, is a superposition of intracell (t2 = 0) or intercell (t1 = 0) dimers, so |p| = 1 > |q| or |q| = 1 > |p|. S2 holds: PQ 0.978 (within 0.001 of INV). S3 holds (random rotation): val eig w = 1 / 2 / 3 / 5 / 10 / 25: 0.602 / 0.909 / 0.919 / 0.919 / 0.917 / 0.915 (c0 = 0; c0 = 12 within 0.001 at every w); rise 0.307 from w = 1 to 2, 0.006 from 2 to 25; windows of 3–5 cells beat the full chain (X 0.910). S4 fails, in the opposite direction: parity about cell 0, w = 1: cell 0 0.693, cell 12 0.953 (position matters, by 0.26 vs 0.000 in random rotation, but the inversion centre is the worst cell). The prediction was badly registered: the T3 ray-split rerun (paper Sec. "Inversion-fixed gauges") had already shown that A_c alone gives 0.65 because it carries no k; S4 contradicted a known result. Reason: the inversion maps A_c <-> B_c, so on cell c every parity eigenstate has psi_B(c) = ±psi_A(c): the pair shows only the parity and |cos(phi/2)| or |sin(phi/2)|, not k; at cell 12 the parity-fixed offset beta = phi/2 − 12k mixes k in. From w = 2 on both positions give 0.948–0.962 (X 0.963). S5 holds for random rotation, fails for random signs; parity takes the second registered outcome. Mean margin percentile of the X trees' errors within their Hamiltonian: random rotation 0.347 ± 0.010 (<= 0.35; error rate by margin quartile, smallest first, 0.136 / 0.050 / 0.035 / 0.033), random signs 0.586 ± 0.079 (rates 0.003 / 0.005 / 0.006 / 0.004), parity 0.572 ± 0.170 (0.002 / 0.002 / 0.001 / 0.002). Error rates on k != 0, pi eigenvectors: 0.064 / 0.004 / 0.0015. Reading (answer to Q1): two regimes. (i) Consistent gauge (solver basis, even with random signs; parity): beta is fixed by a rule, the trees read convention-fixed sites, are near the per-eigenvector ceiling (errors on k != 0, pi eigenvectors 0.2–0.4%; the rest of the 0.96 gap is the k = 0, pi states and the flat-band ray) and their errors are unrelated to the invariant margin. (ii) No convention (random rotation): the trees approximate the gauge-invariant bilinears from any 2–3 neighbouring cells (two cells suffice, position irrelevant), and they fail where the invariant margin is small. Single-eigenvector information is complete in every gauge; what the gauge decides is how the trees read it. Unexpected and unexplained: per-Hamiltonian test accuracy is lower for the exact invariants (0.817) than for X in any gauge (0.948–0.992), although per-eigenvector test accuracy is similar (0.681 vs 0.654–0.745). Hypothesis, untested: an eigenvector's invariants (c, p, q) lie on one curve per ray, so a misplaced tree boundary errs on most of a Hamiltonian's eigenvectors together, while raw amplitudes with gauge-dependent beta decorrelate the errors and let the vote average them; check by the correlation of errors within test Hamiltonians, INV vs X.


## E3b

E3b what function the trees learned, predictions registered 2026-12-01 before any E3b training. Two direct tests (E3's margin test was only correlational). Orbit test: train X trees (paper's tree, ray split, rounds 0–19, the E0/E3 splits) in four gauges (numpy, random signs, parity cell 0, random rotation); apply to every validation eigenvector with k != 0, pi (flat-band rays excluded) a Haar-random O(2) rotation inside its degenerate pair (`gauges.gauge_one(..., "random_rotation")`, one draw per round). The invariants (c, p, q) and the label do not change; only the gauge does. Measure the accuracy before (e = error rate) and after, and the flip rate f (prediction changed); if the tree's errors were independent of the orbit point, f0 = 2 e (1 − e). Decision test (parity about cell 0): trees on the two amplitudes (psi_A(0), psi_A(12)) only (the inversion centre and its best partner, Sec. "Inversion-fixed gauges"); analytic rule: the label of the nearest point on the closed-form curves of Eq. (parity), sqrt(L) (psi_A(c), psi_A(c+m)) = sigma (cos(phi/2 + j pi/2), cos(km + phi/2 + j pi/2)), k = 2 pi q / L, q = 1..L/2−1, all t2/t1, both signs of t1, j, sigma. Computed before training: the analytic rule gives W on 1.000 of the k != 0, pi eigenvectors, on a 1500-Hamiltonian pool sample and on the whole test set (max distance to the curves 4e-3, from the sampling of t2/t1), so two sites carry the full information even next to the boundary. Predictions: O1 (random rotation; the trees learned a gauge-invariant function): accuracy after rotation equal to before within 0.005, and f <= 0.5 f0 (errors are a property of the orbit, i.e. of the invariants, more than of the point on it). O2 (consistent gauges learned the convention): for numpy, random signs and parity, accuracy after rotation <= 0.75 (before >= 0.99) and f >= 0.25. D1: the two-site tree's validation accuracy on k != 0, pi eigenvectors >= 0.99, agreeing with the analytic rule on >= 0.99. D2: on the near-boundary test set (k != 0, pi) the two-site tree's accuracy is <= 0.85 while the analytic rule's is 1.000: the tree reproduces the analytic function where it has training data, not near the boundary. D3: test eigenvectors the tree misclassifies lie closer, in the (psi_A(0), psi_A(12)) plane, to a curve of the opposite label than those it classifies correctly: median distance ratio (errors / correct) <= 0.5. Also produced (not a prediction): the tree's decision map over the plane with the analytic curves (figure candidate). Script: `experiments/e3b_learned.py`.

E3b results (2026-12-01; `experiments/e3b_learned.py`, `results/e3b/<dataset>/{orbit,decision}.json`, `decision_map.png`; 20 rounds each; accuracies are per-eigenvector, validation, k != 0, pi, flat-band rays excluded, so higher than E0's val eig). Orbit test, accuracy before / after rotation, flip rate f, f0 = 2e(1 − e), f / f0: numpy 0.995 / 0.660, 0.341, 0.009, 36; random signs 0.996 / 0.663, 0.339, 0.009, 38; parity 0.9985 / 0.499, 0.501, 0.003, 162; random rotation 0.936 / 0.936, 0.104, 0.119, 0.87. O2 holds in all three consistent gauges (after <= 0.75, f >= 0.25); the parity trees fall exactly to chance: they read nothing but the convention. O1 holds on accuracy and fails on flips (0.87 > 0.5). The accuracy clause was empty, noticed only when scoring: the random-rotation validation set is already in a Haar gauge, so a second Haar rotation leaves its distribution, and the expected accuracy, unchanged by construction. The flip clause is the real test, and it fails: the random-rotation trees' errors are almost independent of where on the orbit an eigenvector sits (an orbit with error fraction e_o contributes 2 e_o (1 − e_o); f = f0 if e_o is the same on every orbit, f = 0 if each orbit is all right or all wrong). So the trees do not compute an invariant function of (c, p, q) that is wrong on hard orbits; they compute a gauge-dependent function that is right on about 94% of almost every orbit, with a mild excess of errors on small-margin orbits (E3 S5, percentile 0.347). E3's reading (ii), "the trees approximate the invariants", is corrected to: their orbit average does, the function does not. Tree sizes (mean leaves / depth): parity 41 / 10, numpy 156 / 24, random signs 174 / 26, random rotation 1983 / 75; top sites in the first three levels: parity A0 (0.43), A48, A2, A4 (the inversion centre and its neighbours); numpy B26, B24 (0.76 together, the biased cells of the D&C driver, E7a); random signs B25, B1, B49, B26, B27, A0, B0 (cells 0 and 25); random rotation spread (no site above 0.05). Decision test (parity, sites A0 and A12): D1 holds (val 0.998, agreement with the analytic rule 0.998). D2 holds (test 0.732 ± 0.033, analytic 1.000): two amplitudes determine W exactly near the boundary, the tree does not find it. D3 fails (median distance to the opposite-label curve, errors / correct 0.83; 0.020 vs 0.024): near the boundary the W = 0 and W = 1 curves approach each other, so every test point is close to an opposite curve and the measure does not separate errors; the map shows the errors at crossings of opposite-label curves in regions where the training rays put few points, where the axis-aligned cells extend the wrong label. Reading (answer to "what do the trees learn"): in a consistent gauge, a lookup of the convention-fixed amplitudes (a 41-leaf tree on A0 and its neighbours for parity), exact where trained and wrong near the boundary although the same two numbers determine W there; in random rotation, a large gauge-dependent function whose errors are spread over the orbits. Neither learns the gauge-invariant rule |q − cp| > |p − cq|.


## E12a

E12a and E12b multi-method attribution, predictions registered 2026-12-05 after T8 (paper Sec. VI and Appendix B) and its on-manifold Shapley check, before any E12 code or run. New dependencies, pinned at implementation: `shap` (TreeSHAP) and a CPU build of `torch`, single-threaded.

Common setup:
- Clean SSH-1, 50 cells, periodic, 81 × 81; the paper's protocol with the ray split and the relgap test set (`ensembling.PROTOCOLS["ssh1"]`, training 10% of the pool).
- Attributions are computed on validation eigenvectors (k != 0, pi unless stated) and reported per site and summed per cell.
- Profiles are normalized to sum 1; uniform is 0.01 per site and 0.02 per cell. A "centred" profile has the uniform level subtracted. Translation covariance is tested by rolling the profile.

**E12a (trees and forests; 5 rounds).**
- Inputs:
  - X in six gauges: numpy, numpy shifted by 7 cells, random signs, parity about cell 0, parity about cell 10, random rotation;
  - P (the E9 features, 2500 per Hamiltonian, one input per Hamiltonian).
- Learners: the paper's tree and a 25-tree forest (same criterion); 1-NN only for permutation importance and on-manifold values.
- Methods:
  - impurity importance;
  - permutation importance (per-eigenvector validation accuracy drop, 3 repeats per site, negative drops set to 0);
  - TreeSHAP path-dependent and interventional (background: 200 training eigenvectors), mean |phi| over 2000 validation eigenvectors;
  - on-manifold Shapley values over cells, computed as in the T8 check but with the model's predictions in place of the exact label (25 nearest of 60 000 reference eigenvectors from the training rays, 300 explained validation eigenvectors, 10 permutations). The exact-label profile is recomputed on the same explained eigenvectors.
- Predictions:
  - **M1 (covariance, A1):** for every method and for tree and forest, cosine(profile(shift 7), roll(profile(numpy), 14 sites)) >= 0.9, and cosine(profile(parity 10), roll(profile(parity 0), 20 sites)) >= 0.9. Site level, except cell level (rolls of 7 and 10 cells) for the on-manifold values. These are sanity properties: both pairs are column permutations of the same data.
  - **M2 (flat under random rotation, A1):** impurity, permutation and both TreeSHAP variants have site-level top-6 share <= 0.15 for tree and forest (E7a clean impurity: 0.08).
  - **M3 (location in the parity gauge, A3, A5):**
    - impurity, permutation and both TreeSHAP variants put their top site at A_0 for tree and forest;
    - the on-manifold values put cell 0 among the 5 lowest-credit cells for every learner.
    - Random signs: reported, no prediction.
  - **M4 (on-manifold values are learner-independent; H9 reformulated):** H9's "closer to the exact rule" has no unique per-site target for X (T8: in invariant coordinates any two neighbouring cells suffice), so H9 is tested as learner dependence.
    - In parity 0 and random signs, the centred on-manifold cell profiles of tree, forest and 1-NN have pairwise cosine >= 0.8, and each has cosine >= 0.8 with the exact-label profile.
    - For permutation importance and interventional TreeSHAP, the tree–forest centred cosine is below the on-manifold one in both gauges.
  - **M5 (agreement on P, A2, H8):** for tree and forest, every method puts >= 0.8 of its mass on bond ranges r = 0, 1 (summed over cells; mean over rounds). The pairwise cosines between methods of the bond-range profile (50 ranges) are >= 0.9.
- Falsifiers:
  - M2 fails for a method with top-6 share > 0.3: that method shows position structure without a gauge convention.
  - M5 fails for any method: the methods disagree on a gauge-invariant input.
- Implementation notes (2026-12-06, written before the full run; `experiments/e12a_attribution.py`):
  - Round r uses E0's split and random_state; the numpy-gauge trees of rounds 0 and 1 reproduce E0's stored importances exactly.
  - The training rays hold only about 51 600 eligible eigenvectors (k != 0, pi; t1 t2 != 0), so the registered 60 000 training-ray references do not exist; all of them are used.
  - An unscored second reference set from the validation rays (60 000, excluding the explained eigenvectors' Hamiltonians) is added. On training rays a fully grown tree and 1-NN reproduce the labels, so the registered variant mostly measures the data; the validation-ray variant also sees the models' errors.
  - On-manifold credit shares are normalized by f(x) − v(empty); explained points with |f(x) − v(empty)| < 0.1 are skipped for that learner (none were in the smoke test).
  - Permutation importance skips features used in no split (their drop is exactly 0; checked identical). The 1-NN permutation importance, reported only, uses 500 eigenvectors.
  - Interventional TreeSHAP uses all 200 background inputs (shap's default masker would silently keep 100).
  - A method whose profile has no mass at all (for example permutation importance of a forest whose trees are redundant, so that no single permuted feature flips the vote) counts as failing the prediction it enters, and is reported as such.
  - Disclosure: in the one-round smoke test (parity 0 and P, scratch output) a warning showed that at least one P profile had zero total mass; which one, and no accuracy or profile value, was seen.

- Results (run 2026-12-06, scored 2026-12-16; `results/e12a/{<input>,summary}.json`; 5 rounds; no result was looked at before scoring). Accuracies (tree / forest; val = validation, test = near-boundary): numpy val eig 0.969 / 0.975, val ham 0.984 / 0.984, test eig 0.754 / 0.912, test ham 1.000 / 1.000; random signs 0.959 / 0.965, test eig 0.737 / 0.902; parity 0 0.963 / 0.964, test eig 0.735 / 0.935; random rotation val eig 0.908 / 0.945, val ham 0.996 / 0.997, test eig 0.654 / 0.761, test ham 0.953 / 0.955; P val and test ham 1.000 for both. Shift 7 and parity 10 match numpy and parity 0. The forest gains 0.11–0.20 per eigenvector near the boundary over the tree in every gauge.
  - **M1 holds.** All 22 cosines 0.974–0.999 (lowest: permutation importance of the forest, shift 7 vs numpy).
  - **M2 fails for the tree, holds for the forest; the falsifier does not trigger.** Top-6 share of the mean-over-rounds profile under random rotation: tree impurity 0.183, permutation 0.258, path SHAP 0.223, interventional SHAP 0.216 (bound 0.15, falsifier 0.3); forest 0.072, 0.102, 0.088, 0.086. Diagnosis (after scoring): a single tree's profile is sparse in every round (top-6 share 0.37–0.54 impurity, 0.51–0.70 permutation), at sites that change from round to round (top site 99, 73, 50, 85, 29 in rounds 0–4), and averaging flattens it (E1, 100 rounds: 0.08). The registered bound was taken from a 100-round average and applied to a 5-round one; that was a registration error. The finding behind it is not: with no gauge convention at all, one tree's explanation looks as sparse as a consistent-gauge signature (parity 0: 0.80–0.84). Sparsity of one model's attribution is not evidence of structure; what distinguishes a gauge rule from chance is that the peaks are reproducible across training draws and move with the rule (A1 needs replication over training sets, not one model). The forest averages over bootstrap draws internally and is flat.
  - **M3 holds.** Parity 0: every method and both learners put their top site at A_0 (cell 0 carries 0.41–0.44 of the tree's profile; cell 25 0.000); the on-manifold values rank cell 0 lowest of the 50 cells for tree, forest and 1-NN. Random signs (report): impurity puts the top site in cell 0 (tree A_0, forest B_0), the other methods in cell 25 (A_25 or B_25); the cell shares are tied (tree: cell 0 0.19–0.25, cell 25 0.23–0.25), the antipodal equivalence of T3, so the top site is a tie-break. NumPy: cells 25 and 26 lead for every method (0.16–0.28 each; cell 0 0.09–0.10), as in E1.
  - **M4 holds, strongly.** Centred on-manifold cell profiles, tree–forest–1-NN pairwise cosines 0.9996–0.9999 (parity 0) and 0.998–1.000 (random signs), each >= 0.998 with the exact-label profile; the unscored validation-ray reference gives the same (>= 0.998). Off-manifold tree–forest cosines are lower: permutation 0.895 / 0.942, interventional SHAP 0.844 / 0.929 (parity 0 / random signs). Reading: on-manifold values evaluate the models only on data, where all three are right on about 97% of eigenvectors, so they describe the data distribution and the label, not the learner; off-manifold methods see where the learners differ.
  - **M5 fails by the letter on one clause; the registered falsifier ("methods disagree on P") applies by the letter, but no method disagrees.** Mass on r = 0, 1: tree 1.000 for every method; forest impurity 0.810, path SHAP 0.820, interventional SHAP 0.857. Bond-range cosines between methods >= 0.999 wherever defined. The failing clause: permutation importance of the forest has no mass in any of the 5 rounds (counted as failing, as set in the implementation notes). Each P tree has 3 leaves and splits on one bond of a random cell; the 25 trees use different cells, so permuting any one feature flips at most one vote and never the majority. Permutation importance is blind to redundancy: it reports a perfect model as using nothing. In the paper this is stated as a method limitation (correlated or redundant features), not as disagreement.
  - Summary for the principles: A1 holds for every method (M1, M3), with the refinement from M2 that covariance and flatness are properties of the attribution's expectation over training draws, not of one model; A5 (M4): on-manifold Shapley values are learner-independent and track the label, off-manifold methods are learner-dependent; H8 holds on P where defined; H9 (as reformulated) holds.


## E12b

**E12b (neural nets; 3 seeds).**
- Nets:
  - MLP 100 → 128 → 128 → 1 (ReLU);
  - transformer over the 50 cells: 2 amplitudes per token embedded linearly to d = 32, 2 pre-LN layers, 4 heads, FFN 64, mean pooling, linear readout. Absolute version: learned positional embeddings. Relative version: a learned per-head circular bias b_h((j − i) mod L), translation-equivariant with invariant pooling.
- Training:
  - AdamW, learning rate 1e-3, weight decay 1e-4, batch 512, binary cross-entropy on per-eigenvector labels (all eigenvectors, as for the trees);
  - early stopping (patience 5, at most 60 epochs) on 10% of the training rays held out from training (never on validation);
  - training size 10% of the pool. MLP learning curves at 2%, 10% and 50% are reported, not scored.
- Gauges: random signs, parity about cell 0, random rotation.
- The three routes:
  - augmentation: the MLP on parity 0 with a fresh uniform fibre rotation of every training eigenvector per epoch (multiply its V_q coordinates (z_A, z_B) by e^{i beta}; a random sign at k = 0, pi);
  - the equivariant architecture: the relative transformer;
  - invariant inputs: MLP 2500 → 128 → 128 → 1 on P and 100 → 128 → 128 → 1 on H (one input per Hamiltonian; H also at delta = 2).
- Attribution:
  - gradient of the logit;
  - fibre fraction |g_fibre|² / (|g_fibre|² + |g_base|²) with g_fibre and g_base from T8;
  - integrated gradients from the zero baseline, and on-manifold integrated gradients along the base at fixed sigma from the nearest boundary point Delta_b = k/2 + j pi/2 (64 steps);
  - attention received per key cell (raw, averaged over layers, heads and queries, and rollout), averaged over validation eigenvectors.
- Probes: k-nearest-neighbour regression (k = 10, 5-fold cross-validation) on each hidden layer (transformer: after pooling), on random-rotation validation eigenvectors with k != 0, pi. Target: the fibre coordinate (cos sigma, sin sigma), mean R².
- KernelSHAP is dropped: interventional SHAP is covered by E12a, and the nets get gradient methods.
- Predictions:
  - **N1 (accuracy):** at 10% training, per-eigenvector validation >= 0.93 (all eigenvectors; ceiling 0.961, E3) and per-Hamiltonian validation >= 0.99 for every X net in every gauge; MLP on P and on clean H per-Hamiltonian validation >= 0.99.
  - **N2 (gauge transfer, H13):** nets trained on parity 0, evaluated on the same validation eigenvectors after a Haar O(2) rotation inside each pair (as in E3b; k != 0, pi). The accuracy drop is:
    - <= 0.03 for the relative transformer, and its largest per-q drop is at one of q = 5, 10, 15, 20 (T8: translations reach only L / gcd(q, L) points of those fibres);
    - <= 0.02 for the augmented MLP;
    - >= 0.10 for the plain MLP and the absolute transformer.
  - **N3 (fibre fraction, A2, H8, H13):** median over validation eigenvectors (k != 0, pi):
    - <= 0.05 for the MLP trained under random rotation, the augmented MLP and the relative transformer;
    - >= 0.2 for the plain MLP and the absolute transformer trained on parity 0 and on random signs;
    - the augmented MLP's fraction exceeds the relative transformer's (H13's residue).
  - **N4 (probes, H14):**
    - the input itself gives fibre R² >= 0.9 (sanity);
    - at the last representation, fibre R² <= 0.3 for the MLP under random rotation, the augmented MLP and the relative transformer;
    - fibre R² >= 0.5 for the plain MLP trained on parity 0.
  - **N5 (readable rule, H14):** MLP on H at delta = 2, training size 50%:
    - per-Hamiltonian validation >= 0.95 (E10 at 50%: tree 0.787, 1-NN 0.890, summed rule 0.962);
    - sign(t2_n) df/dt2_n > 0 and sign(t1_n) df/dt1_n < 0 on >= 90% of (validation Hamiltonian, n) pairs;
    - uniform over cells: the coefficient of variation over n of the mean elasticity |t df/dt| is <= 0.2 for each hopping family;
    - logarithmic: per Hamiltonian, Spearman(|t|, elasticity) over its 100 bonds has median absolute value <= 0.3. The summed-log rule has constant elasticity; a linear rule in |t| would give about 1.
  - **N6 (attention, H12):**
    - (a) two outcomes registered, no preferred one: in the absolute transformer trained on parity 0, cells 0 and 25 are both among the 5 cells with the most attention received (attention follows the gauge as the trees did), or not;
    - (b) the absolute transformer trained under random rotation is flat: largest received share <= 0.03;
    - (c) attention is not an attribution: Spearman correlation over cells between the received-attention profile and the |on-manifold IG| cell profile is <= 0.5 for the absolute transformer in parity 0. Falsified if >= 0.5 in both parity 0 and random signs.
  - **N7 (baselines, A5):** for the MLP in random rotation and in parity 0, the per-eigenvector cosine between two seeds' signed attribution vectors has median >= 0.7 for on-manifold IG, at least 0.2 above zero-baseline IG. The zero-baseline path is radial, off the data, where seeds are unconstrained.
- Implementation notes (2026-12-17, written before the full run; `experiments/e12b_nets.py`, 54 runs):
  - torch 2.15.0+cpu pinned (the newest, 2.16.0, skipped as possibly too recent), one thread per process; numpy, scipy and scikit-learn unchanged.
  - Split: E0's round-0 split for every seed (training 10% of the pool; 2% and 50% drawn with the same generator); 10% of the training rays held out for early stopping on their loss, best weights restored. Seeds change initialization and batch order only, so the seeds of one configuration see the same data and N7 compares them on the same eigenvectors.
  - X inputs are multiplied by sqrt(L) inside the nets (a fixed scale); attributions are taken with respect to the raw input.
  - P and H nets (about 450 training inputs) make 100 passes per epoch, as many samples as an X epoch; with the registered batch of 512 an epoch would otherwise be one gradient step.
  - Augmentation: eigenvectors at k = 0, pi and those not in a single V_q (flat-band rays) get a random sign instead of a fibre rotation.
  - Analyses: rotation test (N2) on 48 000 eligible validation eigenvectors; fibre fraction (N3), integrated gradients and attention on 1000; probes (N4) on 10 000 random-rotation validation eigenvectors. Explained sets are drawn by (Hamiltonian, eigenvector) index, the same in every gauge.
  - N2's per-q clause is scored per seed (the largest per-q drop of every relative-transformer seed at q = 5, 10, 15 or 20).
  - N4 layers: MLP after each hidden layer; transformer mean-pooled after the embedding, after layer 1, and after layer 2 plus the final LayerNorm ("last").
  - N6 is scored on raw received attention; rollout is reported. N6(c) uses the mean |on-manifold IG| per cell.
  - N7: arrays saved for the 10% MLPs in parity 0 and random rotation; per-eigenvector cosine, median over the 1000 eigenvectors, averaged over the three seed pairs.
  - Reported, not scored: MLP learning curves (2%, 10%, 50%) in parity 0 and random rotation, 3 seeds each; the H MLP at delta = 2 with 10% training; per-q fibre fractions; the share of |g|^2 normal to the torus; completeness errors of both IG variants.
  - Smoke tests (scratch output, 1–2 epochs): only timings, epoch counts, file structure and IG completeness errors were looked at (zero baseline about 1e-3 to 1e-2, on-manifold about 1e-4: the path and velocity are right); no accuracy, attribution, probe or score value was seen. A first version used dpsi/dDelta = e_Delta / sqrt 2; corrected to e_Delta / 2 before any completeness check was read. Cost: transformer about 18 s per epoch and 3.5–4 min of analyses (worst case about 23 min per run); MLP runs under 1 min; peak memory 2.2 GB per process.
- Revisions at registration (stated, not hidden):
  - H12's "no cell preference with relative positions" is replaced by N2 and N3. A translation-equivariant model can still show cell structure when the data distribution has it (a consistent gauge); what it guarantees is invariance on the translation subgroup of the fibre.
  - H9 is tested as M4.
- Results (run 2026-12-19, 54 runs, 3 shards, about 75 min; scored from `results/e12b/summary.json`; seed means unless stated):
  - **N1 fails as registered.**
    - Per-eigenvector validation is >= 0.93 for every X net (0.936–0.969) except the absolute transformer under random rotation (0.825: two of three seeds stall at 0.75, one reaches 0.963).
    - Per-Hamiltonian validation is 0.978–0.989 for most X nets, below 0.99. Post hoc diagnosis: all four flat-band half-rays (t1 = 0 or t2 = 0, 160 Hamiltonians, 50-fold degenerate bands, dimer eigenvectors off the plane-wave torus) fall in validation and none in training. 0.98352 is exactly 80 errors out of 4854, i.e. two of those rays. Retrained seed-0 MLPs (parity 0 and random rotation, reproducing the logged accuracies exactly) make every per-Hamiltonian error on these rays; without them validation is 1.000. The bound is scored as registered; the diagnosis is reported beside it.
    - P and clean H: 1.000 / 1.000 per Hamiltonian (holds).
  - **N2 holds.** Rotation drop: relative transformer 0.003, with largest per-q drop at q = 20, 20, 10 (every seed in the predicted set); augmented MLP 0.0005; plain MLP 0.392; absolute transformer 0.280.
  - **N3 fails on one clause.**
    - <= 0.05: MLP under random rotation 0.007, augmented 0.004, relative transformer 0.0005 (holds).
    - Augmented above relative: holds.
    - >= 0.2 holds for random signs (MLP 0.50, absolute transformer 0.44) and fails for parity 0 (0.158, 0.196).
    - Also: the relative transformer's fibre fraction is <= 0.001 in every gauge. About 80–95% of |g|² is normal to the torus in every net, so most of the input gradient points off the data manifold.
  - **N4 fails.**
    - Input R² 0.978 (sanity holds); relative transformer last R² −0.09 (holds); plain MLP in parity 0, 0.885 (holds).
    - MLP under random rotation 0.915 and augmented MLP 0.912, against <= 0.3: the hidden layers keep the fibre coordinate decodable although the output ignores it (N3 fibre fraction <= 0.007). Decodability by a probe is not use by the model.
    - Transformer probes after the embedding are uninformative by construction: mean pooling a linear embedding of a plane wave with k != 0 cancels. That layer is reported, not interpreted.
  - **N5 fails on every clause.** Validation 0.942; sign agreement t2 0.70, t1 0.69; CV of elasticity 0.41 / 0.38; median |Spearman(|t|, elasticity)| 0.63. The net does not use the summed-log rule. Caveat: at delta = 2 the H net overfits at once: holdout loss is best after the first epoch (100 passes), training loss reaches 1e-5, holdout loss rises 0.25 → 0.47. The scored net is the early-stopped one.
  - **N6.**
    - (a) The second registered outcome: cells 0 and 25 are not in the top 5 (parity 0: 2, 48, 16, 38, 34).
    - (b) Fails narrowly: largest share under random rotation 0.0303 against 0.03 (uniform 0.02).
    - (c) Falsified: Spearman(raw attention, |on-manifold IG|) 0.93 in parity 0 and 0.90 in random signs, and also 0.89 under random rotation, where the data prefer no cell. Attention and IG agree with each other, on the model's own cell structure. Agreement between two attributions is not evidence that either reflects the data. Top cells come in pairs 25 cells apart (random signs 38/13, 37/12; random rotation 34/9, 33/8). Rollout gives the same top 5.
  - **N7 fails.** Seed-pair cosine, on-manifold vs zero-baseline IG: random rotation 0.205 vs 0.060; parity 0 0.760 vs 0.745. Reading (hypothesis, to test): IG is elementwise, so the normal part of the gradient (most of |g|²) enters each coordinate's attribution and cancels only in the sum. An on-manifold path does not make a coordinate attribution on-manifold.
  - Reported, not scored:
    - MLP learning curves, validation per eigenvector: parity 0 0.928 / 0.947 / 0.949 and random rotation 0.907 / 0.936 / 0.943 at 2 / 10 / 50%. Per-Hamiltonian values are not comparable across fractions: the validation set is the pool minus training, so it shrinks with the fraction (4854 Hamiltonians at 10%).
    - The H MLP at delta = 2 with 10% training: 0.943.
    - IG completeness: zero baseline about 0.04, on-manifold about 8e-4.


## E12d

**E12d: tangent-projected integrated gradients.** Registered 2026-12-19, after E12b was scored and before any E12d code or run. It tests the N7 reading: elementwise IG mixes in the normal part of the gradient, which no data constrain.
- Design:
  - The 10% MLPs of E12b (random signs, parity 0, random rotation, augmented parity 0; seeds 0–2) are retrained with the same code and seeds. E12b did not save the weights; retraining is deterministic and reproduced E12b's accuracies exactly in the N1 check.
  - The same 1000 explained validation eigenvectors and the same on-manifold path as E12b: along the base from the nearest boundary point at fixed sigma, 64 steps, velocity v = (dDelta/dt) e_Delta / 2.
  - At each path point the gradient splits into a tangent part g_T = (g·e_beta) e_beta + (g·e_Delta) e_Delta and a normal part g_N = g − g_T.
  - Attributions:
    - unprojected IG, the integral of g ⊙ v (as E12b);
    - tangent-projected IG_T, the integral of g_T ⊙ v;
    - base-projected IG_B, the integral of (g·e_Delta) e_Delta ⊙ v;
    - the normal part IG_N = IG − IG_T;
    - a model-free reference A_geo, the integral of e_Delta ⊙ v, i.e. IG_B with the scalar g·e_Delta replaced by a constant.
  - Identities, as code checks: g_N·v = 0, so IG_N sums to zero per eigenvector. Since e_beta ⊥ e_Delta and |e_Delta| = 1, IG_T and IG_B have the same sum as IG.
- Predictions:
  - **D1 (reproduction):** retrained parity-0 and random-rotation MLPs reproduce E12b's saved on-manifold IG arrays (median relative difference <= 1e-4). The completeness errors of IG_T and IG_B equal IG's to within 1e-6.
  - **D2 (mechanism):** the seed-pair median cosine of IG_T (per eigenvector, averaged over the three pairs) is >= 0.9 in random rotation and in parity 0 (IG: 0.20 and 0.76). Falsified if below 0.7 in random rotation.
  - **D3 (the normal part dominates):** under random rotation, the median of |IG_N| / |IG_T| over eigenvectors is >= 1 for every seed.
  - **D4 (geometry sets the answer):** the median cosine between IG_T and A_geo is >= 0.9 for every net. On the manifold, a coordinate attribution is then fixed by where the coordinates lie along the path, and the model enters only through one scalar function along it.
  - **D5 (fibre term):** for the MLPs trained under random rotation and with augmentation, the median cosine between IG_B and IG_T is >= 0.99. For the parity-0 and random-sign MLPs it is reported.
- Cost: 12 MLP retrainings (10–60 s each) plus 1000 × 64 gradient evaluations per net; under 15 min on one core.
- Implementation notes (written before any run): D4 uses the absolute cosine. A_geo carries the sign of the path direction only, while IG_T carries the sign of the logit change, which is negative on the W = 0 side. D2 and D5 compare signed vectors, as registered. Smoke test (scratch output, 1 epoch, augmented parity-0 MLP, 3 seeds): the only things looked at were timings (about 1 s per epoch, 0.4 s for the IG of 1000 eigenvectors), file structure and the identities (IG_T and IG_B sums equal IG's to 5e-16; |g_N·v| <= 1.3e-15; IG_N sums to zero to 5e-16). No D1–D5 value was seen.
- Results (run 2026-12-19, 12 nets, about 1 min; `results/e12d/summary.json`):
  - **D1 holds.** E12b's on-manifold IG is reproduced on the same eigenvectors (median relative difference 2e-8). Completeness sums agree to 4e-14.
  - **D2 holds.** Seed-pair cosine of IG_T: 0.997 under random rotation, 0.986 in parity 0 (IG: 0.20, 0.76). Also 0.984 with random signs (IG 0.18) and 0.997 for the augmented MLP (IG 0.20).
  - **D3 holds.** |IG_N| / |IG_T| under random rotation is 2.06, 2.03, 2.12. It is 2.1–2.3 with random signs and 3.0–3.3 in parity 0.
  - **D4 fails** for the gauge-dependent nets: |cos(IG_T, A_geo)| is 0.76 with random signs and 0.94–0.95 in parity 0. It is 0.997 under random rotation and 0.998–0.999 with augmentation (holds).
  - **D5 holds:** cos(IG_B, IG_T) is 0.997–0.998 under random rotation and 0.999 with augmentation. Reported: 0.76 with random signs and 0.94–0.95 in parity 0.
  - Reading: in every net, |cos(IG_T, A_geo)| equals cos(IG_B, IG_T) to three digits. The base part of the attribution is the model-free reference, and every departure from it is the fibre term, i.e. the model's use of the gauge.
    - Once the normal part is removed, an on-manifold coordinate attribution contains the data geometry (where each coordinate lies along the path), the logit change (completeness) and the fibre use. Nothing else of the model enters.
    - So D2's seed agreement is mostly geometric: it shows the off-manifold part was the noise, not that IG_T reveals the model.
    - N7's reading is confirmed, and so does the refinement on on-manifold paths: off-manifold gradient components dominate coordinate attributions even on an on-manifold path. On the manifold, coordinate attributions reduce to geometry plus gauge use.

Scripts: `experiments/e12a_attribution.py`, `experiments/e12b_nets.py` (to be written). Cost estimate: E12a under 1 h; E12b dominated by the transformers (about 24 runs at 10–20 min on one core). If that is too slow, the transformers move to a larger machine.


## E12c

E12c attribution under disorder and E7c local chiral marker, predictions registered 2026-12-16, after the E12a run finished and before any E12a result was looked at or scored, and before any E12c/E7c code or run. Motivation: E12a and E12b use clean data only, while disorder is the paper's main route to fixing the gauge by changing the physics (A4). Disordered P and H have exact rules that are additive over cells (the label Lambda = mean_n [ln|t2_n| − ln|t1_n|]; P_summed), so they are the one setting where an attribution's spatial profile has a known target. Prior numbers used here (E9, 100 rounds, impurity of the tree): H at delta = 1 / 2 has 23.9 / 37.5 leaves, family shares t1 0.487 / 0.475, largest cell share of the mean profile 0.034 / 0.026; P largest cell share 0.049 / 0.035, share on r = 0, 1 0.89 / 0.68.

**E12c (trees and forests under disorder; 5 rounds).**
- Data: SSH-1, 50 cells, periodic, 81 × 81, chiral bond disorder delta = 1 and 2, a fresh pattern per Hamiltonian, random signs (the E7b/E9 datasets; delta = 1 is regenerated on this machine and checked against the E9 rule accuracies in `results/e9/`). Splits as E9: whole rays, the margin test set (smallest |Lambda|), training 10% of the pool.
- Inputs: P (the E9 features, 2500) and H (the 100 signed bond amplitudes), one input per Hamiltonian.
- Learners and methods as E12a: tree and 25-tree forest; impurity, permutation (per-Hamiltonian validation accuracy drop, 3 repeats; 1-NN reported only), TreeSHAP path-dependent and interventional (200 training inputs as background), mean |phi| over the validation Hamiltonians. Profiles per feature, then summed per cell (P: the 50 entries P(A_n, B_{n+r}) of cell n over r; H: t1_n and t2_n), per hopping family (H) and per bond range r (P). No on-manifold Shapley values: under disorder the manifold is not known in closed form, and a kNN conditional in 24–37 intrinsic dimensions (E11) is not credible.
- Reference: the exact rule is additive over cells, so its interventional Shapley value per cell is g_n − E[g_n] with g_n = ln|t2_n| − ln|t1_n| (H) and the corresponding term of P_summed; its expected mean-|phi| cell profile is uniform (0.02), with equal family shares for H. Computed analytically on the same validation Hamiltonians and reported next to the learners.
- Predictions:
  - **R1 (no cell preferred on average, A1/A3):** the disordered ensemble is translation invariant (a fresh pattern per Hamiltonian), so the mean-over-rounds cell profile of every method, learner, input and strength has largest cell share <= 0.07 (uniform 0.02; E9's 100-round impurity values 0.026–0.049, here only 5 rounds).
  - **R2 (each model reads few cells, A3):** per round, the tree on H has largest cell share >= 0.15 under impurity in at least 4 of 5 rounds at each strength, and its top cell is not the same in all 5 rounds; the forest on H has per-round largest cell share <= 0.08 under impurity in at least 4 of 5 rounds. A single model's explanation is local while the rule is not; the locality is the learner's.
  - **R3 (bond range on P, A2):** every method, tree and forest, puts >= 0.6 of its mass on r = 0, 1 at delta = 1 and >= 0.45 at delta = 2 (mean over rounds).
  - **R4 (hopping families on H, A2):** for every method and learner, the t2 family's share lies in [0.4, 0.6] (the rule weights both families equally).
  - **R5 (methods agree on invariant inputs, H8):** for the tree on H, the per-round cell profiles of impurity, permutation and both TreeSHAP variants have pairwise cosine >= 0.8 (median over rounds): the methods agree on which cells a given tree reads. On P, the pairwise cosines of the bond-range profiles are >= 0.9 (as M5).
- Falsifiers: R1 fails with a largest cell share > 0.10 for any method (position structure without a gauge or a physical cause); R5 fails for H (methods disagree on a gauge-invariant input).
- Cost: well under 1 h (one input per Hamiltonian).


## E7c

**E7c (local chiral marker; reference, no training).** The marker of Mondragon-Shem, Hughes, Song & Prodan (PRL 113, 046802 (2014)) needs a position operator, so it is computed on open chains with the same disorder patterns and hoppings as the periodic E12c datasets (50 cells, delta = 1 and 2), from P_open, and averaged over the central 25 cells (cells 12–36). Edge and zero-mode effects are expected near the ends and near Lambda = 0.
- **K1:** round(averaged marker) = W = [Lambda > 0] on >= 0.98 of the Hamiltonians with |Lambda| >= 0.2 at each strength.
- **K2 (reported, not scored):** agreement per |Lambda| bin (the E10 bins), and the per-cell marker profile, as the ground-truth locality for the comparison of learner attributions with the physics in the paper (Sec. V B).
- Implementation: open-chain generation is the E6 machinery (`--boundary open`), so E7c and E6 share code.

Script: `experiments/e12c_disorder.py` (E12c and E7c).

Implementation notes (2026-12-16, written before the full run):
- The delta = 1 dataset was regenerated on this machine; its input-level rule accuracies (`e9_projector.py --only rules`) are identical to `results/e9/` at delta = 1 and 2, and the round-0 trees on P and H reproduce E9's stored importances exactly (same split and random_state).
- The analytic rule profile is |z_j − mean_bg z_j| averaged over the 2000 SHAP inputs, with z = ln|t| (H) and z = |P(A_n, B_{n+r})| for r = 0, 1 (P; other features 0): the exact interventional Shapley values of the additive rule score, up to the common factor 1/L, against the same 200 background inputs.
- 1-NN permutation importance (reported) uses all validation Hamiltonians.
- E7c sign: the Mondragon-Shem marker as written gives −W in our hopping convention (t2 on A_n–B_{n+1}); the script multiplies by −1, checked on clean open chains ((0.5, 1) and (1, 2): bulk 1.000; (1, 0.5), (1.5, 1.2): 0.000). Hamiltonians with undefined W (|Lambda| < 1e-3) are skipped.
- Smoke test (delta = 2, one round, scratch output): only timings, file structure and the E9 equality checks were looked at; no accuracy, profile, score or marker value was seen. P 234 s per round (permutation 209 s), H 31 s, marker 12 s, peak memory 1.1 GB.
E12c / E7c results (run 2026-12-16/17, scored 2026-12-17; `results/e12c/{dis1,dis2}_{P,H}.json`, `marker_{dis1,dis2}.json`, `summary.json`; 5 rounds; no result was looked at before scoring). Accuracies per Hamiltonian, val / near-boundary test (tree; forest): delta = 1, P 0.961 / 0.816; 0.994 / 0.944. H 0.859 / 0.690; 0.958 / 0.787. delta = 2, P 0.884 / 0.758; 0.965 / 0.884. H 0.762 / 0.663; 0.894 / 0.754. The tree values match E9's 100-round means (P 0.960 / 0.882, H 0.861 / 0.770 on validation). The forest gains 0.03–0.13 over the tree everywhere and comes close to the summed rule on P (E9 pool: 0.999 at delta = 1, 0.984 at delta = 2; not the same Hamiltonians, so indicative).
- **R1 fails; the falsifier triggers by the letter.** Largest cell share of the mean-over-rounds profile: P tree 0.09–0.13 for every method (bound 0.07, falsifier 0.10); H tree 0.05–0.09 (dis2 permutation 0.088 above 0.07, the rest within); every forest 0.025–0.053; the analytic rule 0.020–0.021. Diagnosis (after scoring): no cell is preferred. A single P tree puts 0.28–0.62 of its weight on one cell (impurity; 6–7 leaves at delta = 1, 14–20 at 2), a different cell in every round (delta = 1: cells 31, 46, 23, 20, 3), and five rounds do not average that down to 0.07; E9's 100-round values (0.035–0.049) are flat. This is M2's registration error repeated (a bound taken from a 100-round average applied to a 5-round one; R1 was registered before M2 was scored). What the falsifier was meant to detect, position structure without a cause, is absent.
- **R2 holds at delta = 1, fails at delta = 2.** H tree, per-round largest cell share (impurity): delta = 1 0.152–0.241 in all 5 rounds, top cells 39, 12, 41, 16, 37; delta = 2 0.113–0.125 (bound 0.15), top cells 35, 36, 17, 17, 40, with 33–40 leaves against 23–28. Forest 0.035–0.071 at both strengths (bound 0.08). The trees are local at both strengths (5–6 times the uniform 0.02) but spread over more cells at delta = 2. The P trees, not scored here, are more local still (0.28–0.62).
- **R3 fails for the forest's permutation importance; holds for every tree method and for the other forest methods.** Mass on r = 0, 1: trees 0.85–0.89 (delta = 1) and 0.71–0.80 (delta = 2); forest impurity and SHAP 0.75–0.78 and 0.55–0.59; forest permutation 0.52 (bound 0.6) and 0.39 (bound 0.45). The forest's permutation profile puts 0.48 and 0.61 of its mass on longer bonds. Post hoc reading (not tested): the r = 0, 1 features are redundant across 50 cells, so permuting any one of them barely moves the forest's vote (the M5 effect in weaker form), while longer-range elements of P, which decay at a rate set by Lambda, are fewer and less redundant in the forest's splits.
- **R4 holds.** t2 share 0.45–0.53 (delta = 1) and 0.50–0.58 (delta = 2) for every method and learner; rule 0.504–0.505.
- **R5 holds; the falsifier does not trigger.** H tree, median per-round cosine between methods' cell profiles 0.87–0.97 (delta = 1) and 0.84–0.97 (delta = 2); P bond-range cosines >= 0.982 for tree and forest.
- **K1 holds at delta = 1, fails narrowly at delta = 2.** Agreement of the rounded central-cell marker with W for |Lambda| >= 0.2: 0.993 (delta = 1) and 0.975 (delta = 2; bound 0.98). By |Lambda| bin (delta = 2): 0.49, 0.61, 0.79 below 0.2; 0.893 in [0.2, 0.4), 0.990 in [0.4, 0.8), 1.000 beyond. The zero mode's localization length is 1 / |Lambda|, 2.5–5 cells in [0.2, 0.4), and the marker averaged over 25 central cells of a 50-cell open chain fluctuates there; it is a finite-size reference near the boundary, exact far from it (median centre average 0.000 and 0.996–0.999 in the two phases).
- 1-NN permutation (reported): largest cell share 0.027–0.084.
- Reading: under disorder, where the exact rule is a sum over cells with a uniform attribution, every attribution method on every learner gets the hopping families right (R4) and agrees with the other methods on what a given model reads (R5); but a single tree reads one or a few cells (R2; P trees even more), a different set in each training draw, and only the average over draws or the forest approaches the rule's uniform profile. The forest is both flatter and more accurate, close to the summed rule on P: an ensemble of trees reading random cells is a crude sum over cells. This repeats E12a's M2 lesson in a setting with a known target: one model's explanation describes that model, and its locality is the learner's, not the physics'.


## E13

E13 Chern insulator (QWZ), predictions registered 2026-12-20 after T7 (paper Sec. VII) and the QWZ generator, before any E13 code or run. E13a: trees, forests, 1-NN and their attributions. E13b: an MLP and its fibre gradient. Twisted boundaries and disorder in m (the boundary-condition and physics routes to gauge fixing) are deferred to an E13c, registered after E13a is scored.

Common setup:
- Data: `data/qwz_L10_periodic_numpy_g81` (81 × 81 grid of (m, t) on [−3, 3] × [−2, 2], periodic 10 × 10 lattice, 200 complex eigenvectors per Hamiltonian). Label C ∈ {−1, 0, 1}; |C| reported, not scored.
- Split: whole symmetry orbits {(±m, ±t)} (`group="orbit"`, A7). Test set: the orbits with the smallest relative gap min|d| / max|d| (`relgap`; the lattice Chern number equals C at every gapped point, so the paper's integer test selects nothing), sized like SSH-1's (1005 / 6561 of the grid). Training: 10% of the pool per round; validation: the rest of the pool; 5 rounds (E0's round seeds).
- Gauges (X datasets, saved with `derive_gauge.py`, about 4.2 GB each):
  - `numpy`: the solver default;
  - `random_phase`: the solver default times a random U(1) phase per eigenvector;
  - `random_rotation`: Haar U(d) in each degenerate subspace;
  - `plane_wave` at site 0 and at site 46 (anchor moved by s = (3, 2), orbital a);
  - `plane_wave` at site 0 followed by `random_phase`: plane waves with a random phase. Its law is translation invariant, because a translation multiplies a plane wave by a phase.
- Inputs:
  - **X**, per eigenvector: (Re ψ, Im ψ), 400 features.
  - **I**, per eigenvector, gauge invariant: (cos kx, cos ky, ⟨σ_z⟩, ⟨O_x⟩). The first two are ⟨(T + T†)/2⟩, which are exact on every degenerate subspace off the doubling lines. Together the four give (k-class, band, M(k)): the line information of T7 and no more.
  - **I_H**, per Hamiltonian: I of all 200 eigenvectors in energy order (800 features). The energy order is physical, so the input is gauge invariant.
  - **P**, per Hamiltonian: the 2 × 2 blocks P(0, δ) of the ground-state projector for all 100 displacements δ (800 reals). P is translation invariant on the periodic lattice; this is checked numerically at implementation.
- Learners: the paper's tree (entropy); a 25-tree forest; 1-NN (Euclidean). Per-eigenvector learners vote per Hamiltonian in two ways: the hard majority vote of the 2020 protocol, and, for the forest, the mean of class probabilities (soft vote).
- Attributions on X, computed on validation eigenvectors:
  - methods: impurity, permutation (validation accuracy drop on 5000 eigenvectors, 3 repeats, negative drops set to 0) and TreeSHAP path-dependent (mean |φ| over 2000 eigenvectors);
  - aggregation: summed over Re, Im and both orbitals into a profile over the 100 sites, normalized to sum 1 (uniform 0.01; top-6 uniform 0.06).
  - On P the same methods are used, and the profiles are summed by displacement δ.
- Reference values, computed at implementation before any training and reported with the results:
  - (i) Ceilings per set (validation, test). The per-eigenvector Bayes accuracy from line information, with a uniform continuous prior over the set's own region: points whose nearest grid point lies in the set, gapped, labels from Eq. (qwz-chern). From it: the hard-vote and mean-posterior ceilings per Hamiltonian, computed as in T7 (i).
  - (ii) Exact rules, expected 1.000 on every gapped point off the doubling lines; anything less is an implementation error:
    - the two-eigenvector rule on I: intersect two lines with different cos ky, then apply Eq. (qwz-chern);
    - Fukui–Hatsugai on P(k) reconstructed from P by Fourier transform: gauge-invariant link products tr(P_1 P_2 P_3 P_4) on the 10 × 10 grid.
- Doubling lines: m = 0, t = 0, t = ±1 (321 grid points). There, degenerate subspaces merge different lines, so one eigenvector can carry two lines (random gauges) and I is a block average. Q1, Q3 and the I items are scored without these points, and reported with them. Everything else is scored on all gapped points.
- Revision at registration (stated, not hidden): T7's ceilings (0.605 per eigenvector, 0.622 hard vote, 0.808 soft vote) use the whole grid's region as the prior. A learner is scored on the validation set, away from the boundary, and on the test set, near it; the region changes the posterior along a line. So the ceilings are recomputed per set (i). They bound learners that generalize smoothly in (m, t). On the discrete grid most lines (cos ky ≠ ±1) pass through exactly one grid point, so exact real inputs could in principle identify the grid point. A learner that exploited this would beat the ceiling: that is Q1's falsifier.


## E13a

**E13a predictions.**
- **Q1 (information limit of the unit, A8):** for every gauge, input X or I, and learner:
  - per-eigenvector validation and test accuracy are each <= that set's ceiling + 0.02;
  - the hard-vote per-Hamiltonian accuracy is <= the hard-vote ceiling + 0.02.
  - Falsifier: any value above its ceiling by > 0.05. Then the one-line statement of T7 is wrong, or the learner exploits grid discreteness; diagnose which.
- **Q2 (the vote is the wrong combiner, A8):** for the forest on I and on X in `plane_wave` site 0, soft-vote per-Hamiltonian validation accuracy >= hard-vote + 0.05. Ceilings, whole grid: 0.808 vs 0.622.
- **Q3 (a larger unit removes the limit, A8):** per-Hamiltonian validation accuracy, on the same information atoms or a gauge-invariant summary of them:
  - I_H: forest and 1-NN >= 0.97, tree >= 0.93;
  - P: forest and 1-NN >= 0.97, tree >= 0.93.
  - Contrast on the same atoms: the tree on I per eigenvector is within [ceiling − 0.05, ceiling + 0.02] on validation. Four invariants are an easy input, so the learner should be nearly Bayes; it is capped by the unit, not by the learner.
- **Q4 (learner limit near the boundary, A8):** on the test set, the tree on P is <= 0.95 per Hamiltonian, while the Fukui-on-P rule gives 1.000. The forest on P is reported. SSH analogue: E9, P trees 0.761 against the summed rule 0.984 near the boundary.
- **Q5 (covariance, A1; sanity):** moving the anchor by s = (3, 2) translates every eigenvector, ψ'(r) = ψ(r − s), which is a column permutation of X. For impurity and TreeSHAP, tree and forest, the cosine between profile(site 46) and profile(site 0) rolled by s on the torus is >= 0.9.
- **Q6 (location in the rule gauge, A3):** in `plane_wave` site 0, the anchor site carries ψ_a = |u_a| (real) and ψ_b = u_b ū_a / |u_a|: a k-independent function of d̂, the analogue of SSH's inversion centre A_c. Its neighbours add e^{ikx} and e^{iky}. Predictions for impurity and TreeSHAP, tree and forest, mean over rounds:
  - the top site is the anchor site (0, 0);
  - the anchor and its 4 nearest neighbours together carry >= 0.25 of the profile (uniform 0.05).
  - The same at site 46 with (3, 2): implied by Q5, not scored separately.
- **Q7 (flat when the gauge law is translation invariant, A1, Prop. flat):** for `random_rotation` and `plane_wave` + `random_phase`, the forest's site-level top-6 share is <= 0.15 (impurity and TreeSHAP; uniform 0.06), with per-eigenvector validation accuracy still within 0.05 of the same learner in `plane_wave` site 0. The tree is reported, not scored: E12a M2 and E12c R1 showed that one tree is sparse in any gauge, and 5 rounds do not average it out.
- **Q8 (a phase is not enough; translation invariance of the law is what flattens, A1):** if the numpy forest's top-6 share is >= 0.2 (a sparse solver signature), then
  - `random_phase` on numpy keeps its location: the cosine between the two site profiles is >= 0.7 (forest, impurity), while `plane_wave` + `random_phase` is flat (Q7).
  - A random U(1) per eigenvector changes Re/Im mixing but not where the moduli sit; a law that is invariant under translations removes position.
  - If the numpy forest is not sparse, Q8 is void, and the numpy signature is reported (no prediction for the solver's complex driver).
- **Q9 (P learners read short displacements, H10):** for tree and forest on P, impurity and TreeSHAP put >= 0.5 of their mass on δ ∈ {0, ±x̂, ±ŷ} (5 of 100 displacements, uniform 0.05). d(k) has Fourier components only there; P(k) = (1 − d̂·σ)/2 adds longer-range blocks that decay with the gap, so the mass on short δ is expected to fall near the boundary (reported per relative-gap tercile). The SSH analogue is E12c R3.
- Reported, not scored: accuracies of every gauge, input and learner on validation and test, per eigenvector and per Hamiltonian; the numpy signature; |C| results; values on the doubling lines; 1-NN on X (on a 20 000-eigenvector validation subsample).

**E13a reference: local Chern marker (no training; as E7c).** Open 20 × 20 lattices on every 4th grid point in m and t (21 × 21 = 441 points). Marker c(r) = 4π Im Σ_α ⟨rα|P X Q Y P|rα⟩ (T7 (g)), averaged over the central 6 × 6 sites.
- **K3:** round(marker) = C on >= 0.98 of the gapped points with relative gap >= 0.1.
- Reported: agreement per relative-gap bin, and the marker's spatial profile, as the physical locality next to Q9.


## E13b

**E13b (MLP; 3 seeds, 10% training, X per eigenvector).**
- Architecture and training: as E12b's MLP on 400 inputs (inputs scaled by L inside the net), early stopping on held-out training orbits.
- Gauges and routes:
  - plain, trained on `plane_wave` site 0;
  - plain, trained on `random_rotation`;
  - augmented: `plane_wave` inputs with a fresh Haar U(d) per eigenvector in every batch.
- Fibre at ψ: the tangent space of the gauge orbit, spanned by iψ and, for the other members v_j of ψ's degenerate subspace, v_j and i v_j. The fibre fraction is ‖proj_fibre ∇f‖² / ‖∇f‖² for the predicted-class logit.
- Predictions:
  - **B1 (accuracy):** all three runs obey Q1 (per-eigenvector and hard vote at or below the ceilings + 0.02).
  - **B2 (transfer, A1):** after a fresh Haar U(d) rotation of each validation eigenvector, per-eigenvector accuracy drops by:
    - >= 0.15 for the plane-wave-trained MLP;
    - <= 0.02 for the augmented MLP.
    - SSH: E12b N2, plain 0.392, augmented 0.0005.
  - **B3 (fibre fraction, A2):** median over 1000 validation eigenvectors off the TRIM:
    - <= 0.1 for the augmented MLP and the random-rotation MLP;
    - >= 0.3 for the plane-wave-trained MLP.
- Not in E13b: transformers, probes, on-manifold IG; not registered.

E13b amendments (registered 2026-12-21, after E13a was scored and before any E13b code, smoke test or run). B1–B3 were written on 2026-12-20, before E13a was scored. E13a changes how three of them read. The registered clauses are kept and scored as written, except one clause that is withdrawn, with its reason. The new clauses are added beside them.
- **Why.** Four facts from E13a and E12b:
  - (a) The hard-vote values are not bounds (E13a Q1 diagnosis).
  - (b) Per-eigenvector accuracy is capped near 0.63 on validation, and the majority class (C = 0) is 0.507 of the pool. E13a's learners sat at 0.45–0.55. A transfer drop of 0.15 (B2) would need the rotated net below the majority-class rate. SSH's thresholds came from nets at 0.94.
  - (c) B3 divides by ‖∇f‖². E12b's N3 divided by the fibre and base parts only, and found 80–95% of |g|² normal to the data manifold. So B3's numbers are not comparable with N3's.
  - (d) E13a's post hoc finding: trees, forests and 1-NN sit at the Gibbs level (0.527 on validation, round 0), not the Bayes level (0.629). A net trained with cross-entropy and early stopping estimates posteriors, so it tests whether that gap belongs to the learner or to the input.
- **B1, amended (information limit, A8).** Every net (the three X MLPs and the I MLP below): per-eigenvector validation and test accuracy off the merged points <= that set's ceiling + 0.02. Round 0: validation 0.629, test 0.602.
  - The registered hard-vote clause is withdrawn. Its "ceiling" is the vote of the Bayes per-eigenvector predictions, which is not a bound (E13a Q1).
  - Hard and soft votes are reported next to the Bayes vote values: round-0 validation 0.676 hard, 0.850 soft.
- **B2, kept as registered and scored.** It is read with (b) in mind.
- **B2b, added (transfer as invariance of the prediction).** The fraction of validation eigenvectors whose predicted class is unchanged by a fresh Haar U(d) rotation:
  - >= 0.95 for the augmented MLP and for the MLP trained on `random_rotation`;
  - <= 0.80 for the MLP trained on `plane_wave`.
  - Unlike the accuracy drop, this fraction is not capped by the information limit. An invariant classifier gives 1.
- **B3, kept as registered and scored.** The denominator is ‖∇f‖².
- **B3b, added (the E12b N3 definition).** The fibre fraction is ‖g_F‖² / (‖g_F‖² + ‖g_B‖²), with the same thresholds as B3: <= 0.1 for the augmented and random-rotation MLPs, >= 0.3 for the plane-wave MLP.
  - g_B is the projection on the horizontal base tangents b_μ = Σ_{n ∉ block} |n⟩⟨n| ∂_μH |ψ⟩ / (E − E_n), for μ ∈ {m, t}. This gives two real directions, made orthogonal to the fibre.
  - H is linear in m and t, so ∂_μH is exact.
  - Reported: the share of ‖∇f‖² normal to fibre + base, and the random-direction baseline (2d − 1)/400 (0.0075 for d = 2, 0.0175 for d = 4).
- **B4, added (learner vs information limit, A8; tests (d)).**
  - (a) An MLP on I (4 → 128 → 128 → 3, 3 seeds) reaches per-eigenvector validation >= 0.60 off the merged points. Bayes is 0.629, the trees 0.469–0.479.
  - (b) Each of the three X MLPs reaches >= 0.58: above the Gibbs level 0.527, below Bayes.
  - (c) The I MLP's soft vote (mean softmax) per Hamiltonian is >= its hard vote + 0.05. This is Q2 retried with a learner whose probabilities are not near-hard. Bayes values: 0.850 vs 0.676.
  - Reading:
    - if (a) holds and (b) fails, the X nets' limit is computing the quadratic invariants from 400 inputs, not label noise;
    - if (a) fails, the Gibbs gap is not specific to trees;
    - if (c) fails while (a) holds, the soft-vote gain needs more than a calibrated per-eigenvector learner.
- **Implementation decisions (fixed now):**
  - Split: the registered QWZ protocol, round-0 split for every seed. 10% of the training orbits are held out for early stopping, never validation. Seeds 0–2 change initialization and batch order only.
  - Nets: 400 → 128 → 128 → 3 (ReLU). X inputs are multiplied by L inside the net, and attributions are taken with respect to the raw input. The I net gets its four inputs unscaled.
  - Training: AdamW (lr 1e-3, weight decay 1e-4), batch 512, cross-entropy, patience 5, at most 60 epochs, best weights restored. It uses all gapped training eigenvectors, merged points included (as E13a). Torch runs single-threaded with deterministic algorithms, and the weights are saved this time; E12d had to retrain.
  - Augmentation: each training eigenvector is rotated by a fresh Haar U(d) of its degenerate block (tolerance 1e-8, as `gauges.py`) every epoch. Each eigenvector is seen once per epoch, so this equals "every batch".
  - Attribution target: the log-softmax of the predicted class, in place of "the predicted-class logit". Three logits are defined only up to a common shift, and a gradient of one logit would include that shift's gradient.
  - Fibre at ψ: the real embedding of iψ and of v_j, i v_j for the other members of ψ's block, orthonormalized. Dimension 2d − 1.
  - Explained set: 1000 validation eigenvectors off the merged points in blocks of d = 2 or 4 (k ≠ −k), drawn by (Hamiltonian, eigenvector) index and the same for every net. Each net is explained on its own training gauge: `plane_wave` for the plane-wave and augmented MLPs, `random_rotation` for the third.
  - Rotation test (B2, B2b): all eigenvectors of 500 validation Hamiltonians off the merged points (100 000 eigenvectors), rotated by `gauges.transform(..., "random_rotation", seed=1)`. Seed 0 is the training dataset. Each net is compared with itself on the same eigenvectors before and after.
  - Data: regenerated on this machine (`qwz_L10_periodic_numpy_g81`, then `plane_wave_site0` and `random_rotation_seed0`).
    - `plane_wave` is a rule, so it matches E13a's to rounding.
    - `random_rotation` depends on the solver's basis and is not bit-identical to E13a's.
    - I is gauge invariant and is computed as in `e13_chern.py`.
    - E13a and E13b numbers are compared statistically, not bit for bit.
  - Scoring is off the merged points, as E13a; values with them are reported.
  - Script: `experiments/e13b_nets.py`, reusing E12b's training loop and E13a's loaders. The smoke test goes to scratch output; only timings, memory, epoch counts and file structure are looked at.
- **Implementation notes (2026-12-21, written before any data, smoke test or learner run):**
  - Base rank. The d = 2 blocks are the rows kx ∈ {0, π} or ky ∈ {0, π}, minus the TRIM. There d has one in-plane component that does not depend on m or t, and m and t both move only d_z. So b_m and b_t are parallel, and the base has one real direction, not two. ~~The d = 4 blocks have two.~~ Corrected 2026-12-24, after the run, when the random-direction baseline was computed: every block has base rank 1. m and t enter d(k) = (sin kx, sin ky, m + cos kx + t cos ky) only through d_z, so an eigenvector depends on (m, t) only through its line value m + t cos ky (T7's one-line statement), and b_t = cos ky b_m. Checked on 300 explained eigenvectors: (d, rank) = (2, 1) 96 times, (4, 1) 204 times. The code keeps tangents by rank, so no score changes; only the B3b baseline below uses the corrected rank.
  - So tangents are kept by rank (SVD, cutoff 1e-8 relative), not assumed to be two. B3b's denominator uses the base that exists. The TRIM (d = 1, d̂ fixed, base zero) are outside the explained set by registration.
  - Geometry tests (`tests/test_e13b.py`, generic point of a 4 × 4 lattice):
    - ∂H is exact;
    - fibre and base are orthonormal, with fibre dimension 2d − 1;
    - the gradient of the gauge-invariant ⟨σ_z⟩ has no fibre component;
    - b_μ reproduces the finite-difference derivative of each block projector, dP = Σ_j (b_j v_j† + v_j b_j†), to 1e-6.
  - The first test point (m, t) = (0.7, 0.4) had an accidental 4-fold merge of different cos kx, the merged-point case. The test now checks that its point is generic.
  - Data, regenerated on a 4-core machine (4 cores, 15 GB) on 2026-12-21:
    - generation took 1.5 min (labels 1600 / 3255 / 1600, 106 gapless, lattice Chern = C at every gapped point);
    - `plane_wave_site0` took 2 min, `random_rotation_seed0` 17 s;
    - eigen-equation and orthonormality checks 4e-15;
    - split and merged points reproduce E13a exactly (test 1008, pool 5447, merged 431, validation 4903 / 4536 off the merged points).
  - Smoke test (2026-12-21; 1 epoch per run, all 12 runs and the summary, scratch output, deleted unread). Only timings, peak memory, epoch counts and file structure were looked at; no accuracy, rotation, fibre or score value was seen.
    - Per run: about 3 s per training epoch (the augmented run included), accuracy 7 s, rotation test 2 s, fibre analysis 1 s.
    - Peak RSS 4.9–5.5 GB, mostly memory-mapped dataset pages, which parallel runs share.
    - Full run estimate: at most 60 epochs, so under 5 min per run, about 20 min for all 12 runs on 4 cores.

E13b results (run 2026-12-24 on a 4-core machine, 12 runs in 4 shards, about 4 min; scored from `results/e13b/summary.json`; no result was looked at before scoring). Seed means, round-0 split, off the merged points unless stated. Ceilings: validation 0.629 per eigenvector, Bayes votes 0.676 hard and 0.850 soft; test 0.602 / 0.698 / 0.848.

| Net | Val eig | Val hard | Val soft | Test eig | Epochs |
|---|---|---|---|---|---|
| MLP on I | 0.596 | 0.656 | 0.783 | 0.456 | 18–32 |
| MLP X plane_wave0 | 0.581 | 0.505 | 0.714 | 0.472 | 18–29 |
| MLP X random_rotation | 0.534 | 0.478 | 0.540 | 0.472 | 12–14 |
| MLP X plane_wave0, augmented | 0.575 | 0.474 | 0.700 | 0.475 | 22–31 |

Rotation test (100 000 eigenvectors of 500 validation Hamiltonians), accuracy before → after, unchanged predictions: plane wave 0.586 → 0.500, 0.689; random rotation 0.537 → 0.537, 0.721; augmented 0.580 → 0.578, 0.888.

Fibre fractions (median over 1000 eigenvectors), B3 (over ‖∇f‖²) / B3b (over fibre + base) / share normal to fibre + base: plane wave 0.009 / 0.246 / 0.955; random rotation 0.009 / 0.549 / 0.979; augmented 0.004 / 0.133 / 0.964. By block size, B3b for d = 2 / d = 4: plane wave 0.09 / 0.34, random rotation 0.26 / 0.68, augmented 0.07 / 0.16. For a gradient pointing in a random direction within fibre + base, B3b is 3/4 for d = 2 and 7/8 for d = 4 (base rank 1, see the correction above).

- **B1 holds.** Every net is below its ceiling on validation (0.534–0.596 against 0.629) and on test (0.456–0.475 against 0.602).
- **B2 fails on the plane-wave clause.** Drop 0.085 against >= 0.15. The rotated plane-wave net falls to 0.500, the majority-class rate (pool 0.507), as anticipated in amendment (b): the information cap limits the drop. Augmented drop 0.002 (holds).
- **B2b fails on two of three clauses.** Unchanged predictions: augmented 0.888 and random rotation 0.721, against >= 0.95; plane wave 0.689 against <= 0.80 (holds). Post hoc caveat, not tested: on ambiguous eigenvectors the posterior is nearly flat, so small output changes flip the argmax. "An invariant classifier gives 1" holds only for exact invariance.
- **B3 fails on the plane-wave clause.** 0.009 against >= 0.3; the other two hold (<= 0.009). As in E12b, 95–98% of |g|² is normal to the data, so a fraction over ‖∇f‖² is near zero for every net and does not separate them. This was the reason for B3b.
- **B3b fails on all three clauses.** Plane wave 0.246 (>= 0.3), augmented 0.133 (<= 0.1), random rotation 0.549 (<= 0.1). The ordering is augmented < plane wave < random rotation. All three are below the random-direction value (0.75–0.875), the random-rotation net least so (0.68 against 0.875 for d = 4).
- **B4 fails on (a) and (b), holds on (c).**
  - (a) MLP on I: 0.596 against >= 0.60 (seeds 0.592–0.599). It closes most of the trees' gap: Bayes 0.629, trees on I 0.469–0.479, forest 0.505.
  - (b) Plane wave 0.581 (holds by 0.001), augmented 0.575 and random rotation 0.534 (fail).
  - (c) Soft minus hard vote for the MLP on I: 0.127 (holds). Q2 retried with a learner whose probabilities are not near-hard. The X nets show the same gain (plane wave 0.714 against 0.505).
  - Registered reading: (a) failed narrowly, so the Gibbs gap is not specific to trees as stated. But the MLP reaches 0.596, against 0.47 for the trees, so most of E13a's learner limit on I was the trees'.
- **Near the boundary** every net is at 0.46–0.48 per eigenvector, below the test Gibbs level (0.513) and far below Bayes (0.602), as in E13a. The learner limit there is not removed by changing the learner.
- **Reading.**
  - A8: the per-eigenvector cap holds again. A calibrated learner on easy invariant inputs comes within 0.03 of Bayes, and its soft vote gains 0.13 over the hard vote. So E13a's Gibbs-level learners and Q2's failure were mostly tree effects. Near the boundary the learner limit stays.
  - A1/A2, a refinement: training on random gauges did not produce an invariant net on QWZ. The random-rotation MLP stays near the Gibbs level (0.534), and its fibre share is near the random-direction value: it learned neither the label nor the invariance. Its accuracy survives rotation only because rotated inputs come from the training distribution. In SSH-1 (E12b) the same route gave 0.936 and fibre fraction 0.007. Augmentation, which shows each eigenvector in a new gauge every epoch (about 25× more distinct inputs), gives the lowest fibre share and near-invariant accuracy, but still flips 11% of predictions. A small fibre fraction signals learned invariance only in a net that has learned the label; the fraction must be read against the random-direction value, and over the tangent space, not over ‖∇f‖².
  - H13 on QWZ: augmentation beats training on random gauges at equal data (0.575 vs 0.534), unlike SSH-1 (0.941 vs 0.936). The sample-efficiency question of H13 is answered here: the random-gauge route needs more data than augmentation when the invariant is hard to learn.


## E13c

**E13c: gauge fixing by the boundary condition and by the physics (A4 on QWZ).** Predictions registered 2026-12-24, after E13a and E13b were scored and before any E13c code, data or run.
- **Question.** T7 (paper Sec. VII) says that twisted boundaries and disorder each reduce the gauge group from ∏ U(d_i) to U(1)^{2L²} and no further, because the eigenvectors are complex. In SSH-1, disorder left only signs. So on QWZ, changing the boundary or the physics cannot by itself give a gauge-free eigenvector, and the remaining U(1) rule should still decide where a signature sits. E13c tests this, along with the information cap (A8) under each route.
- Facts computed before registration (Bloch energies on the 81 × 81 grid; no learner):
  - with the twist θ = (π/2, π/3), degeneracies survive only on t = 0 (81 gapped points) and m = 0 (79), all 2-fold;
  - (π/2, π/2) also keeps t = ±1 (319 points);
  - the smallest twisted bulk gap on the gapped grid is 0.19.
- **Data and gauges** (`qwz`, L = 10, 81 × 81 grid as E13a; generator extensions to be written):
  - **Twisted (`tw`):** θ = (π/2, π/3), implemented as a uniform gauge, a phase e^{iθ_x/L} on every x hop and e^{iθ_y/L} on every y hop.
    - This is gauge-equivalent to a boundary twist, and it keeps the lattice translations exact symmetries. So the eigenvectors are plane waves on the untwisted momentum grid, with Bloch Hamiltonian d(k + θ/L).
    - The anchor rule and the anchor move of E13a carry over unchanged: moving the anchor is a column permutation.
    - (m, t), the gap and C are unchanged; checked at implementation by Fukui–Hatsugai on the twisted momenta.
    - Gauges: `random_phase` (seed 0); the anchor rule at site 0 and at site 46, i.e. (3, 2), orbital a (`plane_wave`, whose blocks are now all one-dimensional off the two lines).
  - **Disordered (`dis`):** periodic boundaries, on-site m_r = m + δ u_r on both orbitals' σ_z term, with u_r ~ U(−1/2, 1/2) on each of the 100 sites. A fresh pattern per Hamiltonian is drawn from default_rng([0, hamiltonian id]). δ = 0.5, 1, 2.
    - Labels: the Chern number from twist angles (Niu–Thouless–Wu), Fukui–Hatsugai links of the occupied projector on an 8 × 8 grid of boundary twists.
    - Convergence is checked on 300 Hamiltonians per δ against a 12 × 12 grid. A Hamiltonian is undefined, and excluded like `winding_exact` NaN, if the gap over the twist grid is below 1e-6 or the two grids disagree.
    - Gauges: `random_phase` at every δ (it neutralizes the solver's phase, as random signs did for SSH-1 in E7b); the anchor rule at sites 0 and 46 at δ = 1.
  - **Clean reference:** the periodic E13a dataset with `random_phase`, on this machine.
  - To fit the disk (47 GB free), `random_phase` is applied in memory, Hamiltonian by Hamiltonian, from the saved base (deterministic in seed and Hamiltonian id; as `gauges.transform` on subsets). Only base and anchor datasets are saved.
- **Split and sets:** as E13a, i.e. whole symmetry orbits and the clean relgap test set (1008 Hamiltonians), with 10% training and 3 rounds (seeds of rounds 0–2).
  - For `dis` the split and test set stay those of the clean parameters. The test set then holds the points nearest the clean boundary, where disorder changes labels.
  - Scored off the merged points of each dataset: block-size histogram not all ones for `tw` and `dis`, E13a's rule for the clean reference.
- **Inputs:** X (Re ψ, Im ψ) per eigenvector; P (E13a's rows of site 0 of the ground-state projector, 800 reals) per Hamiltonian. Under disorder P(0, ·) is local to site 0, the information the local marker uses. I and I_H are not defined under disorder and are not used.
- **Learners:** tree and 25-tree forest on X, with hard and soft votes; tree, forest and 1-NN on P.
- **Attributions on X:** impurity, and TreeSHAP path-dependent on 500 validation eigenvectors (E13a used 2000; reduced for time). Permutation importance is dropped: E13a scored nothing on it. Profiles are aggregated as in E13a (site level, sum 1; top-6 uniform 0.06).
- **Computed at implementation, before any learner** (properties of the data, reported, not predictions):
  - block histograms;
  - for `dis`: label changes against clean C per δ, undefined labels, twist-grid convergence, median participation ratio of the eigenvectors;
  - for `tw`: the per-eigenvector ceilings recomputed as in E13a (i) with the twisted cos ky values (no TRIM), per set;
  - the agreement of the anchor rule's site-46 dataset with site 0 rolled by (3, 2) (expected exact up to rounding for `tw`; not defined for single `dis` inputs).
- **Predictions, twisted boundaries:**
  - **C1 (information cap, A8):** every learner and gauge on X: per-eigenvector validation and test accuracy <= the twisted ceiling of that set + 0.02. The twist changes the gauge group, not the information in one eigenvector: still one line, M(k) = m + t cos k_y. Votes are reported against the Bayes votes, which are not bounds.
  - **C2 (covariance, A1):** impurity profiles, tree and forest: cosine(profile at site 46, profile at site 0 rolled by (3, 2)) >= 0.9. E13a Q5: 0.997 / 0.999.
  - **C3 (the U(1) rule decides the signature, A1, A4):**
    - (a) `random_phase`: forest top-6 share <= 0.15 (impurity and TreeSHAP), with per-eigenvector validation within 0.05 of the forest under the anchor rule at site 0;
    - (b) the anchor rule at site 0: tree impurity top-6 share >= 0.25 (E13a plane_wave0 0.355; random_phase 0.076).
    - Reading: the boundary route removes U(d) but leaves a U(1) per eigenvector, and the stated U(1) rule, not the physics, places the signature.
  - **C4 (no gain in learnability, A3):** forest per-eigenvector validation on `tw` + `random_phase` within ±0.05 of the forest on the clean reference. Both laws are plane waves with a random phase; the twist only moves the momenta.
- **Predictions, disorder:**
  - **C5 (per-eigenvector information, A8):**
    - forest per-eigenvector validation on `dis` + `random_phase` is <= the clean reference + 0.02 at every δ;
    - it does not increase with δ (0.5 >= 1 >= 2, within 0.01).
    - Two readings were open, and this registers the first. Disorder breaks k, so an eigenvector is no longer tied to one line. It could in principle carry more than one constraint, but SSH-1 (E7b) lost per-eigenvector accuracy long before labels changed.
  - **C6 (the invariant input, A4, A8):** P forest per-Hamiltonian validation >= the X forest's soft vote + 0.10 at every δ, and >= 0.90 at δ <= 1. SSH-1 E9 P4: P above the X vote at every δ.
  - **C7 (flat without a rule, A1):** `random_phase` forest top-6 share <= 0.15 (impurity and TreeSHAP) at every δ. SSH-1 E7b R1: 0.063–0.072.
  - **C8 (the rule, not the disorder, places the signature, A1, A4; δ = 1):**
    - (a) tree impurity top-6 share under the anchor rule at site 0 >= 0.25;
    - (b) cosine(profile at site 46, profile at site 0 rolled by (3, 2)) >= 0.9 for impurity, tree and forest.
    - Moving the anchor is not a symmetry of any single disordered Hamiltonian. But the law of fresh patterns is translation invariant, so covariance should hold for the profile averaged over training draws (E12a refinement).
- Falsifier for T7's claim: C3(b) and C8(a) both fail while C2 holds. Then the U(1) rule does not set the signature after the boundary or physics route, and the residual phase is irrelevant to where learners look.
- **Reported, not scored:** all accuracies (per eigenvector and per Hamiltonian, validation and test); P learners on `tw`; the anchor rule at δ = 1 against `random_phase` at δ = 1 (accuracy); TreeSHAP covariance (E13a: forest SHAP failed at 0.726); profiles; the label changes by distance to the clean boundary.
- **Cost estimate.**
  - Labels: 64 twisted diagonalizations per Hamiltonian, about 30 min per δ on one core (3 δ in parallel).
  - Learners: X datasets `tw` × 3 gauges, `dis` × 5, clean reference × 1 = 9; 3 rounds each at about 10 min (fit 3 min, TreeSHAP on 500 about 6 min). About 4.5 CPU hours, about 1.5 h with 3 in parallel (3.2 GB each).
  - P parts: minutes.
  - Disk: about 32 GB of new datasets.
- **Script:** `experiments/e13c_gauge_fixing.py`, reusing E13a's functions. Generator extensions: `boundary="twisted"` (uniform-gauge θ, recorded in metadata and the dataset name) and on-site m disorder for QWZ (`--disorder` with a fresh pattern; label by twist Fukui), each with tests. The smoke test goes to scratch, looking only at timings, memory and files.
- **E13c implementation notes (2026-12-24, written before any learner run):**
  - Generator (`sshgauge/models.py`, `dataset.py`, `naming.py`, `scripts/generate_dataset.py`):
    - `qwz_hamiltonian(..., boundary="twisted", theta, twist="uniform" | "boundary", onsite)`;
    - `models.chern_twist`: boundary-twist Fukui links det(V†V′) of the occupied half on an n × n θ grid;
    - disordered QWZ datasets store the twist-Chern label in `winding_exact` (and `winding_numeric`), the clean C in `winding_clean`, and the smallest twist-grid gap in `twist_gap`;
    - names `qwz_L10_twisted_numpy_g81_th0p5_0p333333` and `qwz_L10_periodic_numpy_g81_dis{δ}_fresh_seed0`;
    - `gauges` allows `plane_wave` on twisted data, since translations commute with the uniform twist.
  - Tests (`tests/test_qwz_e13c.py`, 13):
    - the uniform-twist spectrum equals ±|d(k + θ/L)|;
    - uniform and boundary twist are related by H_u = U† H_b U, with U = diag e^{iθ·r/L};
    - translations commute with H_u;
    - on-site disorder enters σ_z only;
    - `chern_twist` equals C at five clean points (its sign constant was fixed by this test; the first version had it reversed);
    - weak disorder keeps the label;
    - names; generation and reload of tiny twisted and disordered sets, with eigen-equations checked through `dataset.hamiltonian`.
  - Anchor rule under disorder: `gauges` `anchor` at sites 0 and 46, not `plane_wave`. Without translations `plane_wave` cannot separate momenta. For one-dimensional blocks the two rules coincide: the site-0 orbital-a component is made real and positive.
  - Twist-grid convergence: the registration's "a Hamiltonian is undefined if the two grids disagree" is applied to the 300 Hamiltonians per δ where both grids are computed. All Hamiltonians carry the 8 × 8 label. The disagreement rate on the sample is reported in the facts; if it is above 1%, the labels are recomputed on 12 × 12 for all, before any learner run.
  - The 25-tree forest and the tree are E13a's (`ensembling.PAPER["qwz"]`, `FOREST`); TreeSHAP runs on 500 validation eigenvectors, the same (Hamiltonian, eigenvector) pairs in every part.
  - `random_phase` is applied in memory with gauges' draws, default_rng([0, hamiltonian id]), the same phases `derive_gauge.py random_phase --seed 0` would save.
  - Data (2026-12-24/25, 4-core machine, about 80 min in total):
    - `tw` took 1.5 min. Labels as clean (1600 / 3255 / 1600, 106 gapless). 161 Hamiltonians have a degenerate block, 159 of them gapped, as computed before registration (t = 0 and m = 0).
    - Each `dis` set took about 1.5 min plus 18–22 min of twist labels on 4 cores. No degenerate blocks (smallest spacing 1e-4 or more).
    - Derived: `tw` plane_wave at sites 0 and 46; `dis1` anchor at sites 0 and 46. Eigen-equation checks 2–4e-15.
  - Facts (`results/e13c/facts.json`; properties of the data, computed before any learner):
    - Merged (any degenerate block): `tw` 159 gapped points, `dis` none, clean 431 (E13a's rule).
    - Disorder labels, δ = 0.5 / 1 / 2:
      - changed against clean C: 20 / 93 / 366 (0.3 / 1.4 / 5.7%), of which 20 / 91 / 299 fall in the test set;
      - undefined: 0 at every δ (smallest twist-grid gap 1.6e-4 / 2.7e-4 / 2.2e-4);
      - the 106 clean gapless points get labels under disorder, which changes the test set to 1006 and the pool to 5555;
      - 12 × 12 against 8 × 8 twist grid: 0 disagreements of 300 at every δ, so no recomputation is needed.
    - Median participation ratio: 0.27 / 0.23 / 0.18.
    - `tw`:
      - lattice Chern on the twisted 10 × 10 momenta agrees with C on 0.981 of gapped points off the merged ones. The finite grid near the boundary; C itself is a bulk property the twist does not change.
      - Twisted ceilings off the merged points, validation rounds 0–2: per eigenvector 0.631 / 0.635 / 0.632, Bayes hard vote 0.80 / 0.78 / 0.81, Bayes soft vote 0.90 / 0.89 / 0.90. Test: 0.622 / 0.787 / 0.872.
      - The per-eigenvector cap is as clean (0.629). The Bayes votes are higher than clean (0.676 / 0.850), because the twisted grid has no uninformative TRIM and 10 distinct cos k_y values.
    - Anchor move (`tw`): the site-46 dataset equals the site-0 dataset with columns translated by (3, 2) to 1.4e-11 (direction: site j at anchor 46 is site j − (3, 2) at anchor 0, the direction of `roll_profile`).
  - Smoke test (2026-12-25; one round each of `x:tw_rp`, `x:dis1_a0` and `p:dis1`, 3 in parallel, scratch output, deleted unread). Only timings, peak memory and file structure were looked at; no accuracy, profile or score value was seen.
    - X round: fit 3 min, predict 0.3 min, TreeSHAP on 500 eigenvectors 5–7 min, so 8–10 min per round. Peak RSS 4.5 GB, mostly shared memory-mapped pages.
    - P round: under 1 s after the projector cache is built (peak 3.2 GB).
    - Full run: 9 X parts × 3 rounds = 27 rounds, about 4 CPU hours, about 1.5 h with 3 parts in parallel. P parts take seconds. The summary part has not been exercised; it needs all parts.

E13c results (run 2026-12-25 on a 4-core machine, 9 X parts in 3 shards over 4 h 10 min, slower than estimated because the plane-wave parts' TreeSHAP took 30–35 min per round; P parts in seconds; scored from `results/e13c/summary.json`; no result was looked at before scoring). Means over rounds 0–2, off the merged points of each dataset. Twisted ceilings (facts): validation 0.632 per eigenvector, Bayes votes 0.797 hard and 0.896 soft; test 0.622.
- Accuracy on X, forest (tree in brackets); validation per eigenvector / hard / soft; test per eigenvector. Last column: the C = 0 share of validation off the merged points (majority-class rate).

  | Part | Val eig | Hard | Soft | Test eig | C = 0 share |
  |---|---|---|---|---|---|
  | clean_rp | 0.541 (0.484) | 0.534 | 0.584 | 0.462 | 0.497 |
  | tw_rp | 0.557 (0.516) | 0.694 | 0.697 | 0.456 | 0.492 |
  | tw_pw0 | 0.558 (0.557) | 0.759 | 0.770 | 0.448 | 0.492 |
  | tw_pw46 | 0.558 (0.557) | 0.758 | 0.769 | 0.447 | 0.492 |
  | dis0p5_rp | 0.520 (0.444) | 0.524 | 0.524 | 0.447 | 0.509 |
  | dis1_rp | 0.516 (0.444) | 0.512 | 0.512 | 0.416 | 0.510 |
  | dis2_rp | 0.503 (0.440) | 0.502 | 0.501 | 0.343 | 0.503 |
  | dis1_a0 | 0.541 (0.469) | 0.552 | 0.558 | 0.426 | 0.510 |
  | dis1_a46 | 0.541 (0.466) | 0.552 | 0.559 | 0.426 | 0.510 |

- P per Hamiltonian, validation off merged (test off merged), tree / forest / 1-NN:
  - tw: 0.974 / 0.990 / 0.999 (0.666 / 0.748 / 0.900);
  - dis0p5: 0.983 / 0.995 / 0.999 (0.868 / 0.955 / 0.979);
  - dis1: 0.975 / 0.994 / 0.994 (0.832 / 0.944 / 0.955);
  - dis2: 0.962 / 0.984 / 0.963 (0.826 / 0.934 / 0.856).
- Top-6 shares (uniform 0.06), impurity tree / forest, TreeSHAP tree / forest:
  - clean_rp 0.079 / 0.063 / 0.138 / 0.075; tw_rp 0.094 / 0.062 / 0.205 / 0.082;
  - tw_pw0 0.245 / 0.099 / 0.175 / 0.131 (tree impurity per round 0.276 / 0.258 / 0.223); tw_pw46 0.248 / 0.099 / 0.184 / 0.148;
  - dis_rp at δ = 0.5 / 1 / 2: impurity forest 0.062 at every δ; TreeSHAP forest 0.075 / 0.074 / 0.081;
  - dis1_a0 0.126 / 0.084 / 0.282 / 0.128 (tree impurity per round 0.130 / 0.140 / 0.117); dis1_a46 0.121 / 0.083 / 0.277 / 0.126.
- Covariance, cosine(site-23 anchor profile, site-0 profile translated by (3, 2)), impurity tree / forest, TreeSHAP tree / forest:
  - tw: 0.949 / 0.999 / 0.887 / 0.795;
  - dis1: 0.993 / 1.000 / 0.976 / 0.994.
- **Scores:**
  - **C1 holds.** Every twisted learner and gauge is at or below the twisted ceiling + 0.02: validation 0.516–0.558 against 0.632, test 0.433–0.456 against 0.622. The plane-wave forest's hard vote, 0.759, comes within 0.04 of the Bayes hard vote (0.797), which is not a bound.
  - **C2 holds:** impurity tree 0.949, forest 0.999.
  - **C3 fails.** (a) holds: random_phase forest top-6 0.062 (impurity) and 0.082 (TreeSHAP), accuracy 0.557 against 0.558 under the anchor rule. (b) fails narrowly: the anchor-rule tree's impurity top-6 is 0.245 against the threshold 0.25 (rounds 0.276, 0.258, 0.223; site-46 copy 0.248).
  - **C4 holds:** tw_rp − clean_rp = +0.016.
  - **C5 holds**, near-trivially: 0.520 / 0.516 / 0.503, all below clean 0.541 and non-increasing. These sit only 0.011 / 0.006 / 0.000 above the C = 0 share of the same sets. With a random phase per eigenvector, the X forest learned almost nothing under disorder, so C5 says little about information per eigenvector.
  - **C6 holds:** P forest 0.995 / 0.994 / 0.984 against X soft votes 0.524 / 0.512 / 0.501, a margin of 0.47–0.48; ≥ 0.90 at δ ≤ 1.
  - **C7 holds:** forest top-6 0.062 (impurity) and 0.074–0.081 (TreeSHAP) at every δ.
  - **C8 fails.** (a) fails: tree impurity top-6 0.126 against 0.25. (b) holds: 0.993 / 1.000.
  - **The registered falsifier for T7's claim fires:** C3(b) and C8(a) both fail while C2 holds.
- **Post-hoc diagnostics (computed after scoring; not scores):**
  - Cosine without the translation, as a baseline for C2 and C8(b). tw: impurity tree 0.411, forest 0.917, TreeSHAP tree 0.430, forest 0.720. dis1: 0.895 / 0.980 / 0.419 / 0.894. The tree cosines (rolled 0.95–0.98 against unrolled 0.41–0.43) show the profile moves with the anchor; the forest impurity cosines are near 1 either way, because the forest profiles are nearly flat.
  - Where the anchor-rule mass sits (tree): at the anchor site, 0.047 (site 0) and 0.048 (site 23) for tw impurity, against 0.008 under random_phase; on the anchor's row and column, 0.21 and 0.23 (tw impurity), 0.12 and 0.16 (dis1 impurity), 0.18 and 0.28 (dis1 TreeSHAP), against about 0.10 each when flat. The top sites are the anchor and its row and column: (0, 9), (2, 0), (0, 0), (8, 0), (0, 1), (6, 0) for tw.
  - Accuracy of the anchor rule against random_phase at δ = 1 (reported, not scored): 0.541 against 0.516, i.e. 0.031 and 0.006 above the C = 0 share. Under disorder only the rule gauge leaves the forest anything to learn from X.
- **Reading:**
  - The falsifier fires as registered, and it is recorded as fired. Its stated reading, "the residual phase is irrelevant to where learners look", is not what the data show, and the falsifier was built badly: it treats C2 holding as neutral, but C2 holding with an informative baseline (rolled 0.95, unrolled 0.41 for the tree) already shows that the residual U(1) rule moves the signature. What failed is the magnitude: the thresholds of C3(b) and C8(a) were set from E13a's periodic plane-wave tree (0.355). On twisted boundaries the rule concentrates the tree's mass to 0.245 (about 4× uniform; anchor, row and column); under disorder to 0.126 by impurity and 0.282 by TreeSHAP.
  - A4/T7: the boundary and physics routes remove U(d) and leave one phase per eigenvector. The stated rule for that phase still places the signature (covariance holds, mass on the anchor's row and column); without a rule the profiles are flat (C3(a), C7). The registered thresholds for "places the signature" were too strict for the twisted and disordered data. This is recorded as a failed prediction, not reinterpreted as success; any new threshold would need a new registration.
  - A8: the per-eigenvector cap holds on twisted boundaries (C1). The P input is near-exact on validation at every route (0.98–1.00). Near the boundary only P 1-NN on tw (0.900) and P forest and 1-NN under weak disorder (0.93–0.98) come close. Under disorder X per eigenvector with a random phase is at the majority-class rate, so the gap between X and P (C6) is a learner-and-gauge gap as much as an information gap; E13c cannot separate them.
  - The twist raises vote accuracy (hard 0.69–0.76 against 0.53 periodic), as the Bayes votes predicted (no uninformative TRIM, 10 distinct cos k_y values). Per-eigenvector accuracy barely moves (C4).


## E13d

**E13d: a registered test of the parity selection rule (A3, paper Sec. VII).** Predictions registered 2026-12-27, after the facts below and before any learner code or run. The rule was derived after E13a's results (Q6, Q9). Its learner predictions are tested here on new data: L = 12, which no learner has seen.
- **Facts (no learner; `experiments/e13d_facts.py`, `results/e13d/facts.json`).**
  - Rows of site 0 of P at L = 12 on E13a's 81 × 81 grid: 144 displacements × 8 reals = 1152 features, 384 of them identically zero.
  - The map identities hold to 7e-16:
    - B: (m, t) → (m, −t) flips C;
    - C′: (m, t) → (−m, t) flips C.
  - Classes of the 768 non-constant features:
    - invariant under B only: 192;
    - invariant under C′ only: 168;
    - invariant under both: 216;
    - invariant under neither (sign-carrying): 192, i.e. 0.25.
  - The empirical carriers are exactly the rule's: δ with both components odd (Re P_aa, Re P_bb, Im P_ab, Im P_ba), or both even with δy ≠ 0 (Re P_ab, Re P_ba). 192 of 192, none missed or extra; 16 sit at δ = (±1, ±1).
  - Sign task (C = +1 vs −1, 3200 points):
    - the sign of the best single carrier agrees with sgn C on all of them;
    - every blind single feature agrees on exactly 0.5;
    - 144 of 1064 products of one B-only and one C′-only feature (|δ| ≤ 2) agree above 0.9, the best at 1.0.
  - So the rule says which single features can carry the sign; a set of blind features carries it through products.
- **Protocol.**
  - Data: `data/e13d/P_L12.npz`, the 768 non-constant features; sign task on the 3200 points with C ≠ 0.
  - Splits by symmetry orbit {(±m, ±t)} (A7); an orbit holds both signs. Test: the 15% of orbits with the smallest relative gap (120 of 800). Training: 10% of the remaining orbits; validation: the rest.
  - 5 rounds (seeds 0–4). Learners: tree (entropy), 25-tree forest, 1-NN (Euclidean, standardized features).
  - Feature sets:
    - carriers (192);
    - blind union S₀ = B-only ∪ C′-only ∪ both (576);
    - B-invariant (B-only ∪ both, 408);
    - C′-invariant (C′-only ∪ both, 384);
    - all (768).
  - Attributions: impurity and TreeSHAP (path-dependent, all validation points, class 1).
- **Predictions.**
  - **R0 (exact; a check of the implementation, not of learners).** Every learner on the B-invariant set and on the C′-invariant set: validation and test exactly 0.500. Each orbit contributes pairs with identical inputs and opposite labels.
  - **R1 (carriers suffice).** Tree and forest on carriers ≥ 0.98, on validation and on test.
  - **R2 (where learners look).** Tree and forest on all features: share of impurity and of TreeSHAP on carriers ≥ 0.90 (uniform 0.25), for each of the four (learner, method) pairs.
  - **R3 (the rule is for single features; the learner's geometry decides whether interactions are found, A3).** On the blind union S₀, the Bayes accuracy is 1 (exact products):
    - (a) 1-NN ≥ 0.95 on validation;
    - (b) forest ≥ 0.70 on validation (well above chance, from interactions);
    - (c) tree ≤ 1-NN − 0.10 on validation.
- **Falsifier for the rule as a guide to attributions:** R2 fails for both learners and both methods (share on carriers < 0.5), or R1 fails.
- **Reported, not scored:** all accuracies; the full three-class task (C ∈ {−1, 0, 1}) on all features, with attribution shares by class (carriers, B-only, C′-only, both); the attribution share at δ = (±1, ±1).
- **Script:** `experiments/e13d_parity_rule.py`. The smoke test goes to scratch: timings and files only.
- **Implementation (2026-12-27, before the full run).**
  - Orbit id from |m − 0| and |t − 0| grid indices. Test orbits are ranked by the smallest relative gap in the orbit.
  - 1-NN standardizes with training statistics (zero-variance features left unscaled).
  - TreeSHAP uses class-1 values. The three-class task uses the same split rule over all gapped points.
  - Smoke test (1 round, scratch, deleted unread): sizes 272 training / 2448 validation / 480 test points, as registered; 4.6 s per round. Only timings, sizes and file structure were looked at.

**E13d results (2026-12-27, `results/e13d/`; 5 rounds, 12 s; means; validation / test).** R1, R2 and R3 pass; R0 fails by the letter (implementation check, see diagnosis); the falsifier did not fire.

| Clause | Registered | Result | |
|---|---|---|---|
| R0 | B- and C′-invariant sets: exactly 0.500 | tree, forest 0.500 in every round; 1-NN 0.492–0.515 | fail (1-NN) |
| R1 | carriers: tree, forest ≥ 0.98 | 1.000 / 1.000 both | pass |
| R2 | carrier share ≥ 0.90 (uniform 0.25) | tree 1.000 (impurity, TreeSHAP); forest 0.996, 0.995 | pass |
| R3 | blind union: 1-NN ≥ 0.95; forest ≥ 0.70; tree ≤ 1-NN − 0.10 | 1.000; 1.000; 0.760 / 0.750 | pass |

- **R0 diagnosis (post hoc).** On the 3200 scored points the partner inputs agree to ≤ 2.3e-15, but never bit for bit. The registered "exactly" assumed identical inputs. 1-NN picks between two training neighbours at nearly equal distance with opposite labels, so rounding noise decides, and the two partners of a validation pair can get different predictions. With the inputs rounded to 1e-12 (diagnostic), 1-NN gives exactly 0.500 in every round and set. Trees, whose thresholds are not crossed by 1e-15 differences, give exactly 0.500 as registered. The check of the identity holds; the clause as written was wrong for 1-NN.
- **The rule says where learners look (R1, R2).** One carrier decides the sign. Tree and forest put all, or all but 0.005, of their impurity and TreeSHAP on the 25% of features the rule names. The carriers at (±1, ±1) hold 0.20 (tree) and 0.28 (forest) of the weight.
- **Single features vs sets (R3).** On the 576 individually blind features, 1-NN and the forest are perfect: the forest finds the products of B-only and C′-only features. The single tree reaches 0.76, a learner limit on an exact input (A3, A8). The forest exceeded the registered 0.70 by far.
- **Reported:**
  - three-class task on all features: tree 0.978 / 0.749, forest 1.000 / 0.980;
  - carrier share: tree 0.96, forest 0.81 (the rest on features invariant under both maps, which separate C = 0 from |C| = 1);
  - the tree puts 0.956 of its impurity on δ = (±1, ±1), as E13a's tree did at L = 10 (0.96). The diagonal preference replicates at a new size.
- **For the principles:**
  - A3 on QWZ is now predicted, not only explained: a parity selection rule derived from the label's symmetries says which single features can carry the label, and the learners' attributions sit there.
  - The rule constrains single features only. Sets of blind features carry the label through interactions, which a forest or 1-NN finds and a single tree only partly.

Falsifiers for H10: Q1 (beating the ceilings); Q5 or Q6 failing in the rule gauge; Q7 failing for a translation-invariant law with accuracy kept; Q3 failing for both P and I_H.

Scripts: `experiments/e13_chern.py` (E13a and K3; derived datasets via `scripts/derive_gauge.py`), `experiments/e13b_nets.py`.


## E13a

E13a implementation notes (2026-12-20, written before any learner was run):
- **Merged points replace the doubling lines.** A check of the two-eigenvector rule (a reference, not a learner) recovered (m, t) only to 0.014 at some points off the registered lines. The cause is degeneracies T7 missed:
  - on |m| = |t| the k_y = 0 (m = −t) or k_y = π (m = t) row of each band is flat at |E| = 1, giving subspaces of dimension 10;
  - at 60 isolated grid points, |d| of two mirror orbits coincides (dimension 8).
  - Both merge different lines, like the doubling lines (paper Sec. VII; tests).
  - The exclusion is now stated by rule: a Hamiltonian whose block-size histogram (tolerance 1e-8) differs from the generic {1: 8, 2: 32, 4: 32}. That is 431 gapped points: 371 on the lines m = 0, t = 0, t = ±1, |m| = |t|, and 60 isolated. The registered 321-point exclusion is a subset.
  - The registered rationale is unchanged (one line per eigenvector); only its list was incomplete. Everything scored "off the doubling lines" is now scored off these 431 points.
- Ceilings use the set's region including merged points as the prior region, and are evaluated on the set's points off the merged ones (the scored values) and on all of them (reported).
- Vote ties: learners' hard votes break ties to the first class (−1), as `np.argmax`; ceiling ties are credited if the true class is among the tied, so the ceilings stay upper bounds.
- TreeSHAP for three classes: per feature, the mean over inputs of the sum over classes of |φ|.
- I and P are computed once from the numpy dataset and cached in `data/e13_cache/` (not in git). Gauge invariance of I off the merged points (against `plane_wave` site 0) and translation invariance of P are checked in the reference part.
- Reference part (run 2026-12-20; references, not learner results, so read before the runs):
  - checks: I gauge invariant to 4e-15, P translation invariant to 8e-16;
  - two-eigenvector rule: 1.000 off the merged points on pool and test, (m, t) recovered to 4e-15 (0.994 / 0.988 with merged points);
  - Fukui on P: 1.000 everywhere;
  - test set 1008 Hamiltonians (relgap <= 0.040);
  - ceilings off merged points, validation (rounds 0–4): per eigenvector 0.629–0.636, hard vote 0.656–0.708, soft vote 0.842–0.871; test: 0.602, 0.698, 0.848; whole grid 0.605 / 0.630 / 0.814 (T7: 0.605 / 0.622 / 0.808; the hard-vote difference is the optimistic tie credit).
- Smoke test (one round of `x:random_rotation` and of `inv`, scratch output, deleted unread): only timings and memory were looked at.
  - X round: 27.6 min (fit 2.7, predict 0.6, 1-NN 0.6, permutation 0.8, TreeSHAP 22.7), peak 3.2 GB;
  - inv round 31 s, 0.6 GB.
  - So at most 3 X parts run at once (14 GB of RAM).

E13a results (run 2026-12-20/21 on a 12-core machine, about 7.5 h, 3 parts at a time; scored 2026-12-21 from `results/e13/summary.json`; no result was looked at before scoring). Means over 5 rounds. "Off" means off the 431 merged points. Ceilings, off: validation 0.632 per eigenvector, 0.682 Bayes hard vote, 0.855 Bayes soft vote; test 0.602 / 0.698 / 0.848.

Accuracies per eigenvector and per Hamiltonian (hard vote), validation / test:

| Input | Tree, eig | Tree, hard | Forest, eig | Forest, hard | Forest, soft |
|---|---|---|---|---|---|
| X numpy | 0.498 / 0.426 | 0.683 / 0.517 | 0.549 / 0.464 | 0.545 / 0.500 | 0.632 / 0.508 |
| X random_phase | 0.480 / 0.422 | 0.650 / 0.511 | 0.541 / 0.463 | 0.526 / 0.496 | 0.560 / 0.496 |
| X random_rotation | 0.448 / 0.411 | 0.546 / 0.497 | 0.528 / 0.466 | 0.500 / 0.491 | 0.505 / 0.492 |
| X plane_wave0 | 0.501 / 0.432 | 0.616 / 0.505 | 0.502 / 0.431 | 0.607 / 0.499 | 0.674 / 0.519 |
| X plane_wave46 | 0.501 / 0.432 | 0.615 / 0.508 | 0.502 / 0.431 | 0.608 / 0.498 | 0.675 / 0.518 |
| X plane_wave0 + random_phase | 0.507 / 0.429 | 0.752 / 0.534 | 0.546 / 0.448 | 0.694 / 0.517 | 0.707 / 0.518 |
| I (invariants) | 0.479 / 0.427 | 0.612 / 0.527 | 0.505 / 0.431 | 0.626 / 0.503 | 0.636 / 0.509 |

1-NN on I: 0.502 / 0.432 per eigenvector. 1-NN on X (20 000 validation eigenvectors): 0.44–0.50.

Per-Hamiltonian inputs, validation / test:
- I_H: tree 0.880 / 0.615, forest 0.958 / 0.694, 1-NN 0.915 / 0.673;
- P: tree 0.988 / 0.832, forest 0.996 / 0.962, 1-NN 1.000 / 0.998.

Exact rules on the same Hamiltonians: 1.000 (off) / 1.000.

Tree sizes: plane_wave 13 500–14 400 leaves; random_rotation about 18 000; numpy about 24 000.

- **Q1 fails; the falsifier triggers by the letter, but on the vote clause only.**
  - The per-eigenvector clause holds everywhere, with a wide margin: every learner, input and gauge is 0.08–0.18 below the validation ceiling and 0.14–0.19 below the test ceiling.
  - Hard votes stay below the Bayes vote, except the tree on plane_wave + random_phase: 0.748 against 0.682 on validation (excess 0.066).
  - Diagnosis: neither registered branch applies. The one-line statement is not wrong, and no learner exploits the grid: per-eigenvector accuracies are far below the line ceiling. The registration took T7's vote values for bounds, which they are not. The hard-vote "ceiling" is the vote of the Bayes per-eigenvector predictions, and a predictor that is worse per eigenvector can win more majorities. Only the per-eigenvector cap is a bound.
  - T7's claim (no learner or gauge can make the 2020 protocol exceed 0.62) is corrected in the paper (Sec. VII and the A8 paragraph).
- **Post hoc (not registered): the learners sit at the Gibbs level, not the Bayes level.**
  - With the same line posteriors, E[p(true class)] is 0.527 on validation (round 0) and 0.513 on test.
  - The forests (0.50–0.55) sit at it; the trees and 1-NN (0.45–0.51) are slightly below it; all learners are below it near the boundary (0.41–0.47).
  - Fully grown trees and 1-NN on ambiguous inputs reproduce the label noise of the training set instead of predicting the most probable class.
  - So on QWZ a learner limit (A8) sits on top of the information limit: about 0.10 below the Bayes cap.
- **Q2 fails.** Soft minus hard vote: forest on I 0.011 (bound 0.05); forest on X plane_wave0 0.067 (holds). The forests' class probabilities come from fully grown trees and are close to hard votes, so averaging them gains little (soft votes 0.50–0.71 against the Bayes soft vote 0.855).
- **Q3 fails for I_H and for the contrast; holds for P.**
  - Validation off merged points:
    - I_H: tree 0.884, forest 0.957, 1-NN 0.918 (bounds 0.93 / 0.97);
    - P: tree 0.989, forest 0.997, 1-NN 1.000.
  - Contrast: the tree on I is 0.469 per eigenvector against the ceiling 0.632 (bound >= 0.582), at the Gibbs level, not near Bayes.
  - Reading: the larger unit removes the information cap. P, where (m, t) are smooth functions of the input, is learned almost exactly (1-NN 0.998 even near the boundary). I_H, where the intersection must be computed from 800 numbers in energy order, is learned only partly from about 545 training Hamiltonians.
- **Q4 holds.** Near the boundary: tree on P 0.832, against the Fukui-on-P rule 1.000; forest 0.962 and 1-NN 0.998 (reported).
- **Q5 fails on one of four.** Cosine, anchor moved: impurity tree 0.997, impurity forest 0.999, SHAP tree 0.997, SHAP forest 0.726. The forest's SHAP profile is weakly structured (top-6 share 0.17), so its residual structure is noise-dominated.
- **Q6 fails.**
  - The tree's SHAP profile has its top site at the anchor (0, 0), and the anchor plus its 4 neighbours carry 0.256 of it (holds). The tree's impurity profile has its top site at (2, 0), with near share 0.183. Forests do not localize (top sites (0, 9) and (1, 5); near shares 0.07–0.08).
  - The tree profiles use the anchor (0, 0), its ±y neighbours (0, ±1), and the even-distance sites on the anchor's row, (±2, 0) and (±4, 0). The ±x neighbours are absent.
  - Not explained: why ±2 along x and ±1 along y. Possibly a blind-partner effect: the x hopping mixes orbitals with a phase i, and the y hopping carries t. Open.
  - Explained post hoc by the QWZ parity selection rule (2026-12-26, paper Sec. VII; `checks/t7_addendum_checks.py`, items (k), (l)). In the anchored plane-wave gauge, the map (m, t) → (−m, −t) keeps C and multiplies orbital-a amplitudes by (−1)^x. The map (m, t) → (m, −t) flips C and multiplies them by (−1)^y. So x-odd features are sign-symmetric in every class, x-even y-odd features carry the sign of C, and x-even y-even features carry only |C|. The E13a tree put 0.18 of its mass on x-odd sites (uniform 0.50). Why these particular even-x sites were chosen is not derived.
- **Q7 holds.** Forest top-6 shares, impurity / SHAP: random_rotation 0.061 / 0.067, plane_wave + random_phase 0.062 / 0.072 (uniform 0.06). Accuracies are not lower but higher than in plane_wave0 (per eigenvector +0.025, +0.044).
- **Q8 void.** The numpy forest's top-6 share is 0.064: the complex solver's default eigenvectors (zheevd through numpy) show no positional preference, unlike SSH-1's real divide-and-conquer driver (cells 0 and L/2). Reported: cosine between numpy and random_phase profiles 0.9997; numpy trees' top-6 shares 0.08–0.16.
- **Q9 fails: the P learners read the diagonal displacements, not the nearest ones.**
  - Mass on δ ∈ {0, ±x̂, ±ŷ}: tree 0.000, forest 0.034 (impurity and SHAP).
  - The tree puts 0.96 of its impurity on δ = (±1, ±1); the forest puts 0.44 there.
  - By relative-gap tercile (SHAP, forest): 0.032, 0.033, 0.036, no trend.
  - Post hoc reading, not tested: within the topological strips the label is sgn(m) sgn(t), a product. In P(k) = (1 − d̂·σ)/2, the sign of t enters through cos ky and that of m through the constant term. The lowest Fourier components that carry both together are those at δ = (±1, ±1) (cos kx cos ky terms of 1/|d|). To derive.
  - Derived (2026-12-26, paper Sec. VII; `checks/t7_addendum_checks.py`, items (m), (n)). Under the two maps, P_δ(m, −t) = (−1)^δy P_δ^T and P_δ(−m, t) = (−1)^(δx+δy) (δ_δ0 − P_δ). A component carries the sign of C only at δ with both components odd (Re P_aa, Re P_bb, Im P_ab, Im P_ba), or both even with δy ≠ 0 (Re P_ab, Re P_ba). The nearest such δ are (±1, ±1). δ = 0 and the nearest neighbours carry no sign. The E13a class means confirm this with no exception; the tree put 0.978 on both-odd δ.
- **K3 holds.** The rounded central marker equals C on 278 / 278 gapped points with relative gap >= 0.1. By bin: [0, 0.02) 0.50, [0.02, 0.05) 0.86, [0.05, 0.1) 1.00.
- **Reading.**
  - A8 on QWZ: the information cap per eigenvector holds and binds. Every per-eigenvector learner sits about 0.10 below it, at the Gibbs level, and the gauge barely matters for accuracy (0.45–0.55 in every gauge). A larger gauge-invariant unit removes the cap (P: 1-NN exact, forest near exact; I_H partly).
  - A1: holds. Covariance under the anchor move (impurity, tree SHAP); flat attributions for translation-invariant gauge laws with accuracy kept (Q7); the complex solver gauge is flat by itself (Q8 void).
  - A3: the location predictions (Q6, Q9) failed in detail. The readability argument picked the anchor correctly for one method, but the trees' partners (±2 along x, ±1 along y) and the P learners' diagonal displacements were not predicted.
  - The vote clause exposed a wrong claim in T7, now corrected.
  - H10: A1 and A8 generalize to QWZ. A3's specific site predictions do not transfer from SSH's closed forms without a QWZ derivation of which partners resolve k. Cost estimate: 4 gauges to derive (about 2 min each, 17 GB of disk). Trees and forests on about 110 000 × 400 training rows, 5 rounds per gauge and input: a few hours on 12 cores in parallel shards. K3: about 5 min.


## E17

**E17 registration (2026-12-27, after the facts above and before any learner code, data or run).** Predictions L1–L8 for Task A. Task B (ZINC) is decided after scoring.
- **Protocol.**
  - Data: 1000 graphs per family, n = 48, generated as in `e17_facts.py` with new seeds. Two anchors per graph, drawn at random.
  - Family groups trained separately: G1 = sbm2 + er; G2 = circ + torus; G2′ = circ_p + torus_p.
  - Input x_i: the node's and the anchor's coordinates on the first k_eff ≤ 8 modes, plus λ_2…λ_9 (24 reals). Modes beyond k_eff are set to zero, with λ = 0.
  - Labels: the main rule on every group; the control rule on G1 and G2′ only.
  - Splits by group of graphs. Graphs with identical spectra (rounded to 1e-9) form one group, which catches isomorphic copies. Both anchors of a graph go to its set.
  - Sets: training 50%, validation 25%, test 25% of groups. 10% of the training groups are held out for early stopping of nets.
  - Validation: all non-excluded nodes of the validation groups. Test: the 20% of non-excluded test nodes with the smallest |K_ia| / max_j |K_ja|, the near-boundary analogue.
  - 3 rounds (seeds 0–2, new split and draws each). Scored on round means, validation, unless stated.
- **Gauges** (the columns of V, per graph; anchor-dependent where stated):
  - solver (numpy `eigh`);
  - random_sign;
  - random_basis (Haar O(d) in each degenerate eigenspace, then random signs; on G1 the same as random_sign);
  - anchor rule (`_anchor`-type, anchor first, fallback in index order);
  - MAP (sign and basis steps as published).
  - Sanity check: the anchor rule applied after random_basis equals the anchor rule applied after solver, to 1e-10.
- **Learners.**
  - Tree and 25-tree forest (sklearn defaults, as E13a).
  - MLP 24 → 128 → 128 → 1 (AdamW, lr 1e-3, BCE, early stopping, at most 200 epochs).
  - GCN: two layers of normalized-adjacency convolution, width 64, on x_i plus the anchor flag, with an MLP head.
  - Routes:
    - MLP and GCN with random-sign augmentation each epoch (standard practice);
    - MLP with sign and basis augmentation;
    - SignNet-type net: ρ(Σ_j [φ(v_j(i), v_j(a), λ_j) + φ(−v_j(i), −v_j(a), λ_j)]), sign-invariant per mode, not basis-invariant;
    - tree, forest and MLP on invariant features: Π_E(i, a), Π_E(i, i), Π_E(a, a) and λ_E for each of the first eigenspaces, 8 slots.
- **Attributions.** Impurity and TreeSHAP (path-dependent, 1000 validation nodes) for trees; gradient × input, integrated gradients (zero baseline, 32 steps) and KernelSHAP (200 nodes, 100 background) for nets. Profiles over the 24 features are aggregated by role (node i, anchor, λ) and by eigenspace.
- **Exact statement used below.** Under the anchor rule, each eigenspace has one anchor vector u_E with u_E(a) = √Π_E(a, a) > 0, and its other basis vectors vanish at a. So y_i = [Σ_E f(λ_E) √Π_E(a, a) u_E(i) > 0], and the node-i coordinates of the non-anchor vectors carry no information about the label. On G2 this includes every vector odd under the reflection through a, since odd functions vanish at the fixed point a: the parity selection rule of paper Sec. VII, here predicted before training. The anchor-role coordinates of non-anchor vectors are identically zero.
- **Predictions.**
  - **L1 (the anchor mechanism, A1/A3).** On G1 and on G2, main rule:
    - (a) anchor-rule forest validation ≥ 0.90;
    - (b) anchor-rule tree ≥ solver-gauge tree + 0.05, and ≥ MAP tree + 0.05.
    - Reading: a stated rule tied to the anchor turns the bilinear rule into a linear one, as the anchor did in SSH and QWZ.
  - **L2 (sign null, control rule, A1; G1 and G2′).** The control depends on squares only. random_sign against solver: forest validation within ±0.02, and impurity profiles over the 24 features with cosine ≥ 0.95 (tree and forest).
  - **L3 (signs on the main rule, A1; G1).**
    - random_sign against solver: forest validation within ±0.03 (no exploitable solver sign convention relative to a random anchor);
    - impurity profiles, cosine ≥ 0.90 (sign flips do not move information between coordinates).
  - **L4 (basis covariance, A1; G2, main rule).**
    - (a) random_basis forest validation ≤ anchor-rule forest − 0.05, and |solver − random_basis| ≤ 0.03: the solver's basis carries no exploitable convention relative to a random anchor.
    - (b) Within the 2-dimensional eigenspaces, the node-role impurity share of the larger of the two coordinates is, on average over eigenspaces, ≥ 0.85 of the eigenspace's share under the anchor rule and ≤ 0.65 under random_basis (forest).
  - **L5 (zero-information coordinates, the parity rule; G2, anchor rule).** The node-role coordinates of non-anchor vectors carry ≤ 0.05 of the total importance, for tree impurity, forest impurity and TreeSHAP (uniform share about 0.17 for 2-dimensional eigenspaces).
  - **L6 (sign-only routes are not basis-invariant; G2).** On validation nodes, compare predictions before and after a fresh Haar rotation in every degenerate eigenspace (seed 1). Fraction unchanged:
    - (a) MLP and GCN with random-sign augmentation ≤ 0.90; the SignNet-type net ≤ 0.90;
    - (b) MLP with sign and basis augmentation ≥ 0.95; the invariant-feature MLP = 1 to rounding.
    - The same nets under fresh random signs: SignNet-type ≥ 0.999.
    - Scored only for nets with validation ≥ 0.85; a net below that is reported, and its clause is void.
  - **L7 (fibre fraction, A2; G2).** The tangent space of the orbit is spanned by the rotation generators of each degenerate eigenspace, acting jointly on the node-i and anchor rows. Fibre fraction = ‖P_fibre ∇f‖² / ‖∇f‖², median over 1000 validation nodes, against the random-direction value r = dim(fibre) / 24 per node (median reported).
    - MLP with sign and basis augmentation ≤ 0.25 r;
    - MLP and GCN with random-sign augmentation ≥ 0.5 r.
    - Same validation condition as L6.
  - **L8 (learner limit, A8).** The rule is a function of x_i, so the Bayes accuracy is 1.
    - G1, main rule: solver-gauge tree validation ≤ 0.90 (the bilinear rule is a learner limit);
    - the tree on invariant features ≥ solver-gauge tree + 0.05.
- **Falsifier for H16:** L1(b), L4(a) and L6(a) all fail. Then gauge rules, gauge randomization and sign-only invariance would not matter on graphs as they did in physics.
- **Reported, not scored:**
  - all accuracies (validation and test, every gauge, learner and route);
  - MAP's failure set and accuracy;
  - accuracy against the eigengap at the cut on G2′ (stability);
  - agreement between attribution methods, and with the exact anchor-rule weights f(λ_E) √Π_E(a, a);
  - gradient × input and integrated-gradient profiles;
  - the anchor-rule fallback set.
- **Script:** `experiments/e17_graph_pe.py`, gauges in `sshgauge/graph_gauges.py` with tests (the rule's exactness in every gauge, gauge invariance of labels and invariant features, the anchor rule's zeros, MAP on small graphs). The smoke test goes to scratch: timings, memory and files only.
- **Implementation decisions (2026-12-27, written before any learner run; the smoke test looked only at timings, errors and file structure).**
  - Data: graphs whose first non-trivial eigenspace exceeds 8 modes (empty cut) are redrawn: 1 circ, 3 torus.
  - Data facts at full size (no learner):
    - G2 holds 689 distinct spectra among 2000 graphs (isomorphic copies; the split by spectrum keeps them together).
    - MAP fails on every first-k eigenspace of G2 (sign step on all simple ones; basis step on all degenerate ones, since a vertex-transitive graph has one distinct axis projection, fewer than the dimension). So MAP = solver on G2, and L1b's MAP comparison on G2 is the solver comparison.
    - On G2′, MAP's sign step fails on 19% (circ_p) and 18% (torus_p) of simple eigenvectors.
    - The anchor-rule fallback is used in 160 (circ_p) and 289 (torus_p) of 2000 samples each, never in G1 or G2.
  - Trees: entropy criterion (as E13a); TreeSHAP values of class 1. Invariant-feature trees get no TreeSHAP (reported clauses only).
  - **L4b and L5 are aggregated by per-row role.** Impurity is per column, and the map from column to eigenspace changes across graphs.
    - L4b is scored on forest TreeSHAP: mean |φ| over the 1000 attribution rows, per eigenspace number e of dimension 2 and position p = 0, 1 (node role), ratio max/sum, mean over e with ≥ 50 rows.
    - L5 impurity shares weight each node column by the fraction of training rows in which it is a non-anchor vector (exact when the role is the same in every row). L5 TreeSHAP shares are per row. Tree and forest TreeSHAP must both pass.
  - Nets:
    - They train on the solver gauge. Augmented routes draw a fresh per-graph transform each epoch, applied jointly to node and anchor coordinates.
    - Inputs are scaled inside the net (coordinates × √48, Π × 48); gradients are taken with respect to the raw inputs.
    - AdamW lr 1e-3, weight decay 1e-4, batch 512 rows (GCN: 32 samples), BCE, patience 5, at most 200 epochs.
    - SignNet-type: φ 3 → 64 → 64, ρ 64 → 128 → 1, padded slots masked. The invariant MLP has 32 inputs, computed from the row features (Π_E from the coordinates within each eigenspace).
  - L6: the rotation test draws Haar O(d) per degenerate eigenspace per graph (seed 1), no sign flips; the sign test draws random signs per mode per graph.
  - L7, GCN: the gradient is taken with respect to the whole graph input (48 × 25). The generators act on the node and anchor coordinate blocks at every node, and r = dim(fibre) / (48 · 25).
  - Attributions:
    - KernelSHAP uses 512 coalitions per node (the default 2096 took 9 min per SignNet in the smoke test).
    - GCN gets gradient × input and integrated gradients only, with respect to the whole graph input, summed over nodes per column.
    - Exact agreement (reported): per row, the Spearman correlation across node slots between |TreeSHAP| and |f(λ) u(a) u(i)| (anchor gauge), averaged over rows.
  - Control rule: trains on all training rows. Its test set is the 20% of test rows with the smallest |h − c| / c. The main rule excludes |K_ia| < 1e-3 max from training and scoring.
  - Runtime (full-size timing): forest TreeSHAP 7–8 min per gauge; about 1 h per (group, round) part; 9 parts, 4 in parallel, about 3 h.

**E17 results (2026-12-27, run 04:50–06:33 UTC, `results/e17/`; 3 rounds, means; validation unless stated).**
- **Scores: 9 of 14 clauses pass; the H16 falsifier did not fire** (L1b and L4a pass).

  | Clause | Registered | Result | |
  |---|---|---|---|
  | L1a G1 | anchor forest ≥ 0.90 | 0.868 | fail |
  | L1a G2 | anchor forest ≥ 0.90 | 0.950 | pass |
  | L1b G1 | anchor tree ≥ solver, MAP tree + 0.05 | 0.796 vs 0.672, 0.693 | pass |
  | L1b G2 | the same | 0.926 vs 0.688, 0.688 (MAP = solver) | pass |
  | L2 G1, G2′ | control: Δ ≤ 0.02, cos ≥ 0.95 | Δ 0.000, 0.002; cos ≥ 0.996 | pass |
  | L3 G1 | main: Δ ≤ 0.03, cos ≥ 0.90 | Δ 0.003; cos 0.988, 0.999 | pass |
  | L4a G2 | random basis ≤ anchor − 0.05; \|solver − random basis\| ≤ 0.03 | 0.774 vs 0.950; 0.771 vs 0.774 | pass |
  | L4b G2 | dim-2 max share ≥ 0.85 anchor, ≤ 0.65 random basis | 0.916, 0.531 | pass |
  | L5 G2 | non-anchor node coordinates ≤ 0.05 | tree imp 0.083, forest imp 0.118, tree SHAP 0.065, forest SHAP 0.080 | fail |
  | L6a G2 | sign-only routes unchanged under rotation ≤ 0.90 | MLP 0.957, GCN 0.967, SignNet 0.995 | fail |
  | L6b G2 | sign + basis aug ≥ 0.95; invariant = 1; SignNet under signs ≥ 0.999 | 0.959; 1.000; 1.000 | pass |
  | L7 G2 | sign + basis aug ≤ 0.25 r; sign-only ≥ 0.5 r | 0.015 (r = 0.167); MLP 0.017 (0.167), GCN 0.0016 (0.0033) | fail |
  | L8 G1 | solver tree ≤ 0.90; invariant tree ≥ + 0.05 | 0.672; 0.855 | pass |

  All nets passed the validity condition (validation 0.95–0.99), so L6 and L7 are scored, not void.
- **Accuracies, validation / test (near-boundary):**
  - Trees in the solver, random-sign, random-basis and MAP gauges: 0.67–0.69 / 0.55–0.57. Forests in those gauges: 0.77–0.81 / 0.58–0.61, in every group.
  - Anchor rule, forest: 0.868 / 0.641 (G1), 0.950 / 0.757 (G2), 0.907 / 0.679 (G2′).
  - Invariant features, forest: 0.909, 0.962, 0.932.
  - Nets: 0.95–0.97 (MLPs, GCN) and 0.993–0.996 (SignNet-type), with test 0.76–0.98.
  - Control rule: 0.84–0.89 forest in every gauge.
- **Reported, not scored:**
  - G2 forest TreeSHAP role shares: node / anchor / λ = 0.85 / 0.03 / 0.11 under the anchor rule; 0.37 / 0.36 / 0.27 under the solver and random basis.
  - Exact-rule agreement (Spearman over node slots): 0.68 (G1), 0.77 (G2), 0.65 (G2′).
  - G2′ anchor-rule forest by gap quintile: 0.90 → 0.92 (solver flat at 0.78).
  - MAP adds 0.01–0.02 over the solver on G1 and G2′ trees and nothing on G2.
- **Reading of the scored clauses:**
  - **The gauge clauses hold on graphs.**
    - A stated rule tied to the anchor raises trees by 0.12–0.24 over the solver and over MAP (L1b).
    - Random signs change nothing where the label is sign-blind, and nothing measurable on the main rule with simple spectra (L2, L3).
    - On symmetric graphs, random bases cost what the anchor rule gains, and the solver's basis is no better than a random one (L4a). Importance follows the basis: 0.92 on one coordinate of each 2-dimensional eigenspace under the rule, 0.53 under random bases (L4b).
    - Invariant inputs remove the learner limit of the bilinear rule (L8).
    - Exactly invariant nets are invariant (L6b).
  - **L6a and L7 failed in one direction: the sign-only routes are nearly basis-invariant on G2 too.**
    - Their predictions survive a fresh rotation as often as the sign-and-basis-augmented MLP's (0.957–0.967 against 0.959; SignNet-type 0.995).
    - Their fibre fractions are as small (0.017 against 0.015, a tenth of the random value; GCN 0.0016 against 0.0033).
    - For every net, the fraction unchanged under rotation equals the fraction unchanged under random signs (0.96–0.97). That level is set by predictions near the decision boundary, not by the kind of transform.
  - **L5 failed narrowly.** Under the anchor rule the non-anchor node coordinates hold 0.065–0.118 of the importance against ≤ 0.05; their share is 0.5 in a random basis.
  - **L1a failed on G1 only** (0.868 against 0.90; G2 0.950).
- **Post-hoc diagnostics (not registered; explanations to be tested before use in the paper):**
  - *L6a / L7:*
    - On a vertex-transitive graph, translating the anchor is an automorphism. It acts on each degenerate eigenspace as an orthogonal map, so the solver's fixed basis appears at a different rotation relative to each anchor. Training on random anchors in the solver gauge is then already augmentation over the basis orbit. The registered prediction assumed it was not.
    - Consistent with this: the solver gauge matches random bases in accuracy (L4a, 0.771 vs 0.774) and in its dim-2 share (0.54 vs 0.53).
    - Test: a sign-only net on G2 trained with one anchor fixed at node 0 for every graph (no orbit in the data) should lose basis invariance.
  - *L5:* on a vertex-transitive graph Π_E(i, i) = d / n at every node (facts), so in a 2-dimensional eigenspace a non-anchor coordinate satisfies |w(i)| = √(d/n − u(i)²). It determines |u(i)| but not its sign: zero information given the anchor coordinates, redundant information without them. "Carry no information" in the registered statement holds conditionally, not marginally. Marginal attributions (impurity, TreeSHAP) credit redundant features, as M5 found for permutation importance.
  - *L1a:* on G2 the anchor-vector value u_E(a) = √(d/n) is the same in every graph, so the rule is linear in the node coordinates with fixed weights f(λ_E) √(d/n). On G1, u_E(a) varies by graph and node, so the rule stays a sum of products that a forest approximates.
- **For the principles:**
  - A1/A4 carry over: stated rules, random gauges and invariant inputs behave on graphs as on SSH and QWZ.
  - A2/A3 gain a qualification: invariance can be learned from data when the data's own symmetries sample the gauge orbit. The orbit gradient then says what the data contained, not which route was used.
  - A8 carries over: invariant features raise trees by 0.18.


## E17b

**E17b registration (2026-12-27, after E17's results; before any code or run).** Tests of the post-hoc readings of L6a/L7 and L5 on G2.
- **Fact (no learner; data/e17/G2.npz, 2-dimensional first-k eigenspaces).** At node 0, numpy's basis is nearly aligned with the node: the angle of the anchor vector Π_E e_0 in the solver basis lies within 1e-6 of a multiple of π/4 in 67% (circ) and 88% (torus) of eigenspaces, concentrated at 0 and π/2 mod π. At random anchors it is spread (|⟨e^{2iθ}⟩| = 0.004 circ, 0.044 torus; 26% and 48% at multiples of π/4). So the solver carries a convention tied to node 0, like numpy's sign bias at cell L/2 in SSH-1. With the anchor fixed at node 0, the data no longer sample the continuous basis orbit, only a discrete set of quarter turns and signs.
- **Protocol.**
  - G2 only, the E17 graphs (data/e17/G2.npz), with one anchor per graph fixed at node 0. Labels, exclusion and splits follow E17: groups by spectrum, 50/25/25, 10% of training groups held out for nets; test is the near-boundary 20%.
  - 3 rounds (seeds 0–2). Nets, training, the rotation test (Haar O(d) per degenerate eigenspace, seed 1) and fibre fractions as in E17.
- **Predictions.**
  - **O1 (no orbit in the data, so no learned basis invariance).** Fixed anchor, solver gauge, MLP with random-sign augmentation: unchanged under rotation ≤ 0.85 and fibre fraction ≥ 0.5 r.
  - **O2 (positive control).** The same data, MLP with sign and basis augmentation: unchanged ≥ 0.95, fibre fraction ≤ 0.25 r.
  - **O3 (a stated rule removes the orbit too).** Random anchors (E17 data), anchor-rule gauge, MLP with random-sign augmentation: unchanged under rotation ≤ 0.85, fibre fraction ≥ 0.5 r. The rotation is applied to the anchor-rule inputs.
  - **O4 (the solver's node-0 convention acts as a stated rule; A4).** Fixed anchor: solver-gauge forest ≥ the E17 random-anchor solver-gauge forest on G2 (0.771) + 0.05, and within 0.05 of the fixed-anchor anchor-rule forest.
  - **O5 (L5's attributed importance is redundancy, not use of signs).** E17 data, random anchors, anchor-rule forest of each round, retrained as in E17. Flip the sign of each non-anchor vector independently per graph (seed 1); this preserves the label and every coordinate's magnitude. Validation accuracy drop ≤ 0.01. Reported, not scored: a Haar O(d−1) rotation among the non-anchor vectors of each eigenspace, which also preserves the label.
  - Validity: O1–O3 are scored only for nets with validation ≥ 0.85; below that, the clause is void.
- **Reading.**
  - If O1 and O3 pass and O2 passes: basis invariance in E17's sign-only nets came from the data's symmetry, and the fibre fraction diagnoses what the data sampled.
  - If O1 fails (invariance without an orbit in the data): the post-hoc reading is wrong, and the sign-only routes are basis-invariant for another reason (architecture or the label's structure).
- **Script:** `experiments/e17b_orbit.py`, reusing `e17_graph_pe.py`. The smoke test goes to scratch: timings and files only.
- **Implementation (2026-12-27, before any full run; the smoke test, 2 epochs into scratch, looked only at timings, errors and files).**
  - Fixed-anchor data: `data/e17b/G2.npz`, built from the E17 graphs (2000 graphs, 94 000 rows, no anchor-rule fallback).
  - O5 transforms are drawn per (graph, anchor) sample, since the anchor-rule basis differs between a graph's two anchors.
  - O4 compares against E17's registered reference 0.771.
  - Estimated full run: about 10–15 min, 3 rounds in parallel.

**E17b results (2026-12-27, `results/e17b/`; 3 rounds, 40 s; validation).** 2 of 5 clauses pass. All nets valid (validation 0.95–0.98, 9–38 epochs).

| Clause | Registered | Result | |
|---|---|---|---|
| O1 fixed anchor, solver, sign-only MLP | unchanged ≤ 0.85; fibre ≥ 0.5 r | 0.955; 0.018 (r = 0.167) | fail |
| O2 fixed anchor, sign + basis aug | unchanged ≥ 0.95; fibre ≤ 0.25 r | 0.960; 0.016 | pass |
| O3 random anchors, anchor-rule inputs, sign-only | unchanged ≤ 0.85; fibre ≥ 0.5 r | 0.882; 0.066 | fail |
| O4 node-0 solver convention as a rule | solver forest ≥ 0.821, within 0.05 of anchor-rule forest | 0.780; anchor-rule 0.947 | fail |
| O5 sign flips of non-anchor vectors | drop ≤ 0.01 | 0.950 → 0.949 (0.001) | pass |

- **The post-hoc orbit reading of E17's L6a/L7 is refuted as registered (O1).** With the anchor fixed at node 0, the sign-only MLP is as basis-invariant as the basis-augmented one (0.955 vs 0.960 unchanged; fibre 0.018 vs 0.016). The registered reading for this outcome: the sign-only routes are basis-invariant for another reason, the architecture or the label's structure. The random anchors were not needed.
- **O3: anchor-rule inputs make the sign-only net less invariant, but not as much as predicted** (0.882 vs 0.955 unchanged; fibre 0.066 vs 0.018, 0.4 r). It is the only net whose predictions change more under rotation than under random signs (0.88 vs 0.98). For every other net in E17 and E17b, the two fractions are equal to within 0.01.
- **O4: numpy's node-0 alignment does not act as a stated rule for trees.** The solver forest is 0.780 at a fixed anchor against 0.771 at random anchors; the anchor rule reaches 0.947. The alignment holds in only 67–88% of eigenspaces, and it leaves quarter turns and swaps free.
- **O5: L5's importance on non-anchor coordinates is not use of their signs.** Flipping them changes 2–3% of forest predictions and accuracy by 0.001; a Haar O(d − 1) rotation among them, likewise 0.002 (reported). This is consistent with redundancy (|w| fixed by u, post hoc).
- **Post hoc (not registered).**
  - The label is a function of the within-eigenspace inner products ⟨v_E(i), v_E(a)⟩, which are exactly basis-invariant. MLPs that fit it to 0.95+ appear to inherit the invariance on the orbit of the data, whatever the training gauge, except when the inputs pin the anchor coordinates to one axis (O3).
  - A test would vary the label: one that depends on a non-invariant coordinate (e.g. one fixed basis vector's value) should make sign-only nets non-invariant. Not registered; decide whether it serves the principles.
- **For the principles:** A2's qualification from E17 changes. A small orbit gradient in a net that learned an invariant label does not show which route was used, or that the data sampled the orbit: here it was there without augmentation and without an orbit in the data. The fibre fraction diagnoses invariance of the learned function, not its cause.


## E15

**E15: the momentum-space positive control (H15, A2, A3, A5).** Facts computed and predictions registered 2026-12-29, before any learner code or run.
- **Literature check (2026-12-29, arXiv:1708.09401, read in full).**
  - Zhang, Shen & Zhai feed the normalized Bloch Hamiltonian h~(k) = h(k)/|h(k)| as (Re, Im) at L + 1 = 33 points.
  - Their CNN has a kernel-2 convolution with 40 channels, a 1 × 1 convolution to 1 channel, a dense layer of 2 neurons and a linear output. It is trained as a regression on w; ReLU everywhere; 310 parameters.
  - **Their key finding for this design:** networks trained on SSH Hamiltonians only do *not* learn the winding formula. They read h at the inversion-symmetric point k = π (their Eq. 5; they work even with L = 2), and fall to about 50% on general chiral Hamiltonians.
  - The winding density Δθ(n) appears in their first layers only when training on general chiral Hamiltonians with w ∈ {−2..2}. They show this by a mechanistic probe (D(n) against Δθ, their Fig. 3), not by attributions.
- **Change from the hypothesis row (written before any code).**
  - H15 as written ("a CNN on SSH-1 h(k) recovers the winding formula") is expected to fail, by Zhang et al.'s own result.
  - E15 therefore has two datasets: D1, SSH-1 as first planned, where the rule is the TRIM shortcut; and D2, Zhang's general chiral class, where the rule is the winding.
  - In each case the learner's rule is identified by behaviour on conflict inputs, *independently of attributions*. The attributions are then scored against it. That is the positive control first planned.
- **Facts (no learner; `experiments/e15_facts.py`, `results/e15/facts.json`).**
  - **D1:** h~(k) of h = t1 + t2 e^{ik} at L = 50 points k = 2πq/50, on the paper's 81 × 81 grid.
    - 6400 gapped points, 3916 distinct inputs (h~ depends on the ray and its sign).
    - Ray split and relative-gap test as for SSH-1: pool 5392 points (1614 rays), test 1008 (344 rays).
    - Three exact rules, each correct on all 6400 points:
      - the TRIM rule T = [Re h~(0) · Re h~(π) < 0]. At k = 0 and π, h~ = (sgn(t1 ± t2), 0) exactly (Im ≤ 5e-15);
      - the discrete winding sum (1/2π) Σ wrap(θ_{n+1} − θ_n);
      - local pair rules (see below).
    - Substitutes for the TRIM points: pairs (q0, q1) with q0 ∈ {0, 1, 2}, q1 ∈ {23, 24, 25} are exact on the pool. On test, (0 or 1, 24 or 25) are exact, while q1 = 23 or q0 = 2 gives 0.96–0.98. So the TRIM *neighbourhood* {49, 0, 1, 24, 25, 26} is exact near the boundary, not only q = 0 and 25.
  - **D2:** h(k) = Σ_{j=−2}^{2} c_j e^{ijk} with c_j complex normal; kept if the relative gap min|h|/max|h| on 4096 points is ≥ 0.02. 6000 per W ∈ {−2..2}, 30 000 in all; relative gap median 0.092.
    - W by root counting equals the discrete winding sum on all of them.
    - The TRIM rule agrees with W on 0.514 of the W ∈ {0, 1} inputs, i.e. chance, as Zhang et al. report.
    - Extrapolation set: J = 3, |W| = 3, 243 inputs (from 40 000 draws, gap ≥ 0.02).
  - **Conflict sets.** Each separates two of the three rules, on inputs one modification away from the data.
    - *Flip-π:* h~(π) → −h~(π). T flips on every input; local pair rules keep W at 48 of 50 pairs. The winding sum of the flipped curve is never W, and equals T on 0.744 of inputs (otherwise −1 or 2).
    - *Twist:* add 2π·s to the phase, ramped over positions 10–18 (steps 0.70 rad), with s = 1 − 2W on D1. The winding becomes 1 − W on all D1 inputs; T and the values at k = 0, π are unchanged (to 7e-16). On D2, s = −1 for W > 0 and +1 otherwise; the winding becomes W + s on 0.9997 of inputs, and the rest are excluded.
    - Behavioural classes on D1:
      - **TRIM reader:** flip → T, twist → original label;
      - **winding computer:** twist → 1 − W;
      - **local voter:** flip → original label, twist → original label.
  - **Attributions of the ideal rules (no learner).** Permutation Shapley values, with the 50 positions as players (both channels together), 32 permutations and a background of 200 training inputs.
    - Ideal f_T: share on {0, 25} is exactly 1.000 on D1 and D2. Sanity check of the code.
    - Ideal f_W on D1: 0.31 (pool) and 0.35 (test) on {0, 25}, 0.65 and 0.75 on the neighbourhood. SSH curves cross the real axis at the TRIM points, so replacements there make seams. On D1, therefore, SHAP *share* separates a TRIM reader (1.0) from a winding computer (about 0.33) but does not single out either.
    - Ideal f_W on D2: share 0.04 on {0, 25}. The median Spearman correlation with the winding density ½(|Δθ_{n−1}| + |Δθ_n|) is only 0.38 (IQR 0.29–0.47), even for the exact rule.
    - **So the winding density is not what an attribution of W looks like.** The learner's attributions are compared with the ideal rule's attributions under the same method, inputs and background. They are not compared with the density.
  - **Gradient of the winding.** The discrete winding is piecewise constant: its finite-difference gradient is 7e-10 on D2 inputs. An exact winding computer has zero gradient on the data, so gradient-based attributions of a winding learner see only the learner's approximation error. This is the topological case of A2: the label is constant on whole connected components of input space, not only on gauge fibres.
  - **Two exact statements (math, no check needed).**
    - (i) A pooled additive model, logit = b + Σ_n g(h~_n, h~_{n+1}), cannot represent the XOR of two distant positions. So it cannot implement T through the TRIM points alone; it can still vote from the pairs around them.
    - (ii) The local term g is defined only up to a coboundary F(θ_{n+1}) − F(θ_n), which sums to zero on every closed curve. The model's own exact decomposition therefore has a gauge freedom, and Zhang's D(n) ∝ Δθ is one choice of it.
- **Protocol.**
  - **Data.** D1 and D2 as in the facts, inputs (50, 2) float32.
    - D1 splits: ray groups, test by relative gap (1008). From the pool, training takes 50% of rays and validation the rest. Ten percent of the training rays are held out for early stopping.
    - D2 splits: test is the 15% with the smallest relative gap (4500). Of the rest, 20 000 random inputs train (10% held out for early stopping) and the remainder (5500) validate.
    - 5 rounds (seeds 0–4) re-draw the splits and the initializations.
  - **Learners.**
    - **CNN-Z:** Zhang's architecture on L = 50 with circular padding. A kernel-2 convolution (2 → 40), ReLU; a 1 × 1 convolution (40 → 1), ReLU; dense 50 → 2, ReLU; linear output. 346 parameters. MSE regression on W; the prediction is round(output).
    - **CNN-P:** pooled and translation-equivariant. A kernel-2 convolution (2 → 40), ReLU; 1 × 1 (40 → 40), ReLU; 1 × 1 (40 → 1) gives g_n; output = b + Σ_n g_n. Same loss and rounding. Its exact decomposition g_n is available.
    - **Training (both CNNs):** Adam, learning rate 1e-3, batch 128, at most 300 epochs, early stopping on held-out MSE with patience 30, best weights restored; torch single-threaded.
    - **Forest and tree** on the 100 features (Re, Im at 50 points): 25 trees (entropy) and a single tree, as in E12a. D1 only; D2 is reported.
  - **Attribution methods.** Evaluated on 300 validation and 300 test inputs per round, aggregated per position (|·| summed over both channels), normalized to shares and averaged.
    - For nets: gradient × input; integrated gradients from a zero baseline (64 steps); permutation Shapley as in the facts (same background rule, 32 permutations).
    - For trees: impurity; permutation importance (validation, 5 repeats); TreeSHAP path-dependent and interventional (background 100 training inputs).
    - Reference profiles: the same Shapley procedure applied to the ideal f_T and f_W on the same inputs and background.
- **Predictions.**
  - **Q1 (Zhang's shortcut, behaviour).** D1-trained CNN-Z:
    - validation and test accuracy ≥ 0.99;
    - on flip-π, agreement with T ≥ 0.9;
    - on the twist set, original prediction kept ≥ 0.9.
    - So CNN-Z is a TRIM reader.
    - The D1 forest: validation ≥ 0.99, test ≥ 0.95, twist kept ≥ 0.9. Its flip-π response is reported, not scored, because the substitutes at q = 1, 24 keep it from flipping.
  - **Q2 (positive control, local rule).** For every D1 learner that Q1's behavioural criteria classify as a TRIM reader, and for every method: share on the TRIM neighbourhood {49, 0, 1, 24, 25, 26} ≥ 0.5 (uniform 0.12).
  - **Q3 (the general class, behaviour).** D2-trained CNN-Z and CNN-P:
    - validation ≥ 0.95, test ≥ 0.85;
    - on the twist set, agreement with W + s ≥ 0.9 (winding computers).
  - **Q4 (CNN-P's local term).** On D2, with g_n fitted across validation inputs and positions:
    - (a) the fit a·wrap(Δθ_n) + F(θ_{n+1}) − F(θ_n) + c, with F a Fourier series of order ≤ 4, has R² ≥ 0.9;
    - (b) cancellation: for each position n, c_n = |∂_n(g_{n−1} + g_n)| / (|∂_n g_{n−1}| + |∂_n g_n|), the gradient taken in the 2-D input at n. Median ≤ 0.3. It is 0 for an exact telescoping winding and about 0.64 for independent local votes.
  - **Q5 (SHAP as a positive control in the topological case).** D2-trained CNN-Z and CNN-P: median cosine between the learner's Shapley profile and ideal f_W's, per input, ≥ 0.8.
  - **Q6 (gradient methods have no reference).** D2-trained nets: the median cosine of the gradient × input profile, and of the integrated-gradients profile, with ideal f_W's Shapley profile is at least 0.2 below Q5's SHAP value, for each net.
- **Falsifier for the positive-control reading:** Q2 fails for a learner that behaviour identifies as a TRIM reader, or Q5 fails for a net that behaviour identifies as a winding computer. In either case, methods miss a rule known independently of them, and their readings on X lose that support.
- **Reported, not scored:**
  - all accuracies;
  - the |W| = 3 extrapolation;
  - flip and twist responses for every learner;
  - the behavioural class of D1-trained CNN-P, by the class rules above (A3: its architecture cannot single out the TRIM points by position);
  - Q4's plain fit a·wrap(Δθ_n) + c, and F's size across seeds (the coboundary gauge);
  - D2 forest accuracies and impurity profile;
  - D1 Shapley cosines with ideal f_T and f_W.
- **Script:** `experiments/e15_momentum.py`. The smoke test goes to scratch, and only timings, sizes and file structure are looked at.
- **Implementation (2026-12-29, before the full run).**
  - Circular padding is done by appending position 0, so conv output n reads positions n and n + 1. CNN-P's g_n is the term on the pair (n, n + 1).
  - The forest and the tree are fitted on training plus holdout; they need no early stopping. TreeSHAP uses class 1 (D1). Negative permutation importances are clipped at 0 before shares are taken.
  - Behaviour on D1 uses all validation inputs. On D2 the twist set excludes the inputs whose winding does not become W + s.
  - The ideal-rule Shapley profiles use the same seed as the learner's, so the background draws and the permutations are identical.
  - Q4(a) is fitted on the first 2000 validation inputs (in index order). Q4(b) and all attributions use the 300 evaluation inputs.
  - Rounds run in parallel processes, single-threaded each.
  - Smoke test: 1 round, 3 epochs, 20 inputs, 4 permutations, in scratch, then deleted. It took 21 s and 0.64 GB. Sizes were as registered (D1: 2432 / 268 / 2692 / 1008; D2: 18 000 / 2000 / 5500 / 4500, extrapolation 243). Only timings, sizes and file structure were looked at.

**E15 results (2026-12-29, `results/e15/`, `summary.json`; 5 rounds, 16 min on 4 cores; means over rounds).** Q3, Q4 and Q5 pass. Q1 and Q6 fail. Q2 fails by the letter, so the falsifier fires by the letter. The D1 failures come from a gap in the facts: they missed an exact rule. See the post-hoc check.

| Clause | Registered | Result | |
|---|---|---|---|
| Q1 | D1 CNN-Z: val, test ≥ 0.99; flip → T ≥ 0.9; twist kept ≥ 0.9. Forest: val ≥ 0.99, test ≥ 0.95, twist kept ≥ 0.9 | CNN-Z: val 0.897, test 0.879 (round 1 collapsed to a constant output, 0.484 / 0.500; the other four rounds val 1.000, test 0.93–1.00); flip → T 0.10, kept 0.90; twist kept 0.999. Forest: val 1.000, test 0.934, twist kept 0.988, flip kept 1.000 | fail |
| Q2 | TRIM neighbourhood share ≥ 0.5 for every method, for learners Q1 classes as TRIM readers | By the letter applies to the forest (its Q1 criterion is the twist alone): impurity 0.009, permutation 0.000, TreeSHAP 0.022 / 0.022 | fail (letter) |
| Q3 | D2 CNN-Z, CNN-P: val ≥ 0.95, test ≥ 0.85, twist → W + s ≥ 0.9 | CNN-Z 1.000 / 0.998, twist 1.000; CNN-P 1.000 / 1.000, twist 1.000 | pass |
| Q4 | CNN-P: (a) coboundary fit R² ≥ 0.9; (b) cancellation median ≤ 0.3 | (a) 0.998 (plain fit 0.887; a = 0.159, close to 1/(2π) = 0.159); (b) 0.21 | pass |
| Q5 | SHAP cosine with ideal f_W ≥ 0.8 | CNN-Z 0.840, CNN-P 0.867 | pass |
| Q6 | gradient × input and IG at least 0.2 below SHAP | gradient × input 0.677 / 0.678, IG 0.716 / 0.721: 0.12–0.19 below | fail |
| Falsifier | Q2 fails for a TRIM reader, or Q5 fails for a winding computer | fires by the letter (Q2, forest); see reading | |

- **Post hoc (not registered; `experiments/e15_posthoc.py`, `results/e15/posthoc_single_position.json`, written after scoring).**
  - On D1, the phase at any single position other than k = 0 and π determines W. In 48 of 50 positions, the labels form 4 arcs on the circle, with angular gaps of 0.0016 rad (next to the TRIM points) to 0.024 rad (q = 12).
  - The TRIM points alone do not (264 and 186 arcs: h~ is ±1 there).
  - This is the per-point solve of h(k) = t1 + t2 e^{ik} at a known k, which is axis-aligned on (cos θ_q, sin θ_q). The facts listed "local pair rules" but did not check single positions. The registration took the TRIM shortcut from Zhang et al., whose SSH family is not our grid over all signs of (t1, t2).
  - So on D1 the TRIM rule is the one exact rule that *no* single position implements, and the learners never needed it.
- **Reading.**
  - **D1 (behaviour first).** Every D1 learner is a local voter by the registered class rules:
    - CNN-Z in its four trained rounds, the forest and the tree: flip kept 1.000, twist kept 0.94–1.00 (tree 0.53–1.00);
    - CNN-P is mixed: flip kept 1.000, twist kept 0.46–0.78.
    - The attributions agree with this behaviour: no method puts mass on the TRIM points (shares 0.000–0.03, against 0.04 uniform), and every learner reads positions away from them. Q2 failed because the forest's Q1 criterion (twist only) cannot tell a TRIM reader from a local voter; the flip-π response, reported as registered, does. The falsifier's intended case, methods missing a rule known from behaviour, did not occur on D1: the behaviour shows a non-TRIM rule, and the methods show non-TRIM mass. It is recorded as fired, not reinterpreted.
  - **D2 (the positive control proper).**
    - Both nets compute the winding by behaviour (twist 1.000). CNN-P extrapolates to |W| = 3 (1.000) and CNN-Z does not (0.696).
    - CNN-P's local term is the winding density up to the coboundary gauge: R² 0.998 with F against 0.887 without, and slope a = 0.159 = 1/(2π). The coboundary term is real, not a fitting artefact: the plain fit leaves 0.11 of the variance.
    - SHAP recovers the ideal winding's attribution (0.84–0.87). Gradient × input and IG recover it less well (0.68–0.72), but by less than registered.
  - **For the principles.**
    - A2: an exact topological invariant has zero gradient on the data, and learned winding computers have *small* gradients: their local terms cancel (median 0.21, against 0 exact and 0.64 for independent votes).
    - A3: the learner's rule follows from which exact rules the input coordinates make simple. On SSH-1 a single position suffices, so nobody computes the winding.
    - The model's own exact decomposition carries a gauge: the coboundary F, so "the local density" is defined only up to it.


## E6

**E6: open boundaries as a gauge-fixing route (A4, H6).** Facts computed and predictions registered 2026-12-29, before any learner run on open chains.
- **Machine check.** The periodic SSH-1 data were regenerated on a second machine. Round 0 of `e0_reproduce.py --features X` does *not* match `results/e0/.../X/state.npz`: the training and per-Hamiltonian metrics are identical, but per-eigenvector validation is 0.9706 against 0.9666 and test 0.7697 against 0.7465. This LAPACK build returns different solver-default bases inside the degenerate subspaces. E6 therefore uses only stated gauges, and no solver-default comparison with stored results is made here.
- **Facts (no learner; `experiments/e6_facts.py`, `results/e6/facts.json`).**
  - **The chain's symmetry.** The open chain (t2 on A_n–B_{n+1}) runs B_0 –t1– A_0 –t2– B_1 … B_49 –t1– A_49. It starts and ends on t1 bonds and is symmetric under the reversal j → 99 − j (B_n ↔ A_{49−n}), whose centre is the t2 bond A_24–B_25.
  - **Every eigenvector in a nondegenerate block is a reversal eigenstate,** ψ(99 − j) = ±ψ(j): 619 648 eigenvectors, largest residual 1.8e-11, parity +1 on half. So open boundaries fix each standing wave's offset by inversion about the chain centre, the inversion gauge of paper Sec. V A about a half-integer centre (between cells 24 and 25), up to a sign.
  - **The residual gauge.** Blocks below the 1e-8 tolerance: 2256 Hamiltonians (all W = 1) have an edge pair, two vectors with 0.996 of their weight on cells 0–2 and 47–49. The 160 flat-band rays t1 t2 = 0 have blocks of 49 and 50. Together these are 3.2% of the eigenvectors.
  - **Protocol sizes** as for periodic SSH-1: pool 5392 (1614 rays), test 1008.
- **Protocol.**
  - The paper's SSH-1 protocol (`e0_reproduce.py`): entropy tree on X, 10% of the pool per round, ray split, relative-gap test, 100 rounds, impurity signature.
  - Gauge: `random_rotation` seed 0, which on open chains is a random sign for every nondegenerate eigenvector and a Haar rotation inside the edge pairs and flat blocks. It is stated and solver-independent.
  - Runs:
    - (a) open chains;
    - (b) periodic chains, same gauge, regenerated here (the control);
    - (c) open chains, solver default (reported only).
  - Results in `results/e6/`.
- **Predictions.**
  - **B1 (the boundary fixes the gauge, A4).**
    - (a) Top-6 share of the signature ≥ 0.5, as for the consistent-rule gauges (0.57–0.79 in Table I).
    - (b) The control (b), periodic random rotation regenerated here, has top-6 share ≤ 0.12 (stored: 0.08).
  - **B2 (where: at the inversion centre, not at the edges).**
    - (a) At least 4 of the top-6 sites lie in cells 22–27 (sites 44–55).
    - (b) The share on the edge cells 0–2 and 47–49 (sites 0–5 and 94–99) is ≤ 0.12, their uniform share.
  - **B3 (accuracy).** Open chains: per-eigenvector validation ≥ 0.93; per-Hamiltonian validation ≥ 0.98. The flat-band rays are known misses, as in Table I.
- **Falsifier for "boundaries act as an inversion rule":** top-6 share < 0.3, or edge share > 0.3 (the original expectation of an edge-localized signature).
- **Reported, not scored:**
  - test accuracies;
  - the full signatures and their top sites;
  - run (c) and its cosine with (a);
  - the share of the two central cells 24 and 25.
- **Implementation.** Data: `scripts/generate_dataset.py --model ssh1 --boundary open` and `scripts/derive_gauge.py random_rotation --seed 0`, for open and periodic. No new learner code: the runs use `experiments/e0_reproduce.py --source <gauge dataset> --features X --rounds 100 --results results/e6`, and the score comes from `summary.json` and `signature.npy` (`experiments/e6_score.py`, to be written before the runs finish). No smoke test was needed: the runner is the one used for E0 and E1.

**E6 results (2026-12-29; `results/e6/`, `results/e6/summary.json`; 100 rounds each; the score was computed by `experiments/e6_score.py`, written before the runs finished).** B1 and B3 pass. B2 fails and the falsifier fires: the signature sits at the chain ends as much as at the centre.

| Clause | Registered | Result | |
|---|---|---|---|
| B1a | open, random rotation: top-6 share ≥ 0.5 | 0.570 | pass |
| B1b | periodic control, same gauge: top-6 ≤ 0.12 | 0.085 (stored E1: 0.08) | pass |
| B2a | ≥ 4 of the top-6 sites in cells 22–27 | 2 (sites 98, 1, 32, 67, 51, 48) | fail |
| B2b | edge share (cells 0–2, 47–49) ≤ 0.12 | 0.508 | fail |
| B3 | per-eigenvector val ≥ 0.93; per-Hamiltonian val ≥ 0.98 | 0.984; 0.985 | pass |
| Falsifier | top-6 < 0.3 or edge share > 0.3 | edge share 0.508 | fired |

- **Reported.**
  - Test accuracies, open: 0.715 per eigenvector, 0.872 per Hamiltonian (periodic control 0.652 and 0.940).
  - Solver default on open chains: top-6 share 0.578, edge share 0.42, cosine with the random-rotation signature 0.885.
  - Central cells 24–25 share: 0.123 (control 0.044).
- **Post hoc (descriptive, not registered; `results/e6/posthoc_reversal.json`).**
  - The top-6 sites form three reversal pairs, j and 99 − j:
    - (1, 98), the chain-end sites B_0 and A_49;
    - (48, 51), the central bond A_24–B_25;
    - (32, 67).
  - The signature's cosine with its own reversal is 0.988. The flat periodic control also gives 0.974, so this number is informative only for a sparse signature.
  - The two end sites alone carry 0.33 (control 0.02).
- **Reading.**
  - A4 holds: boundaries fix the gauge. A per-Hamiltonian random sign leaves a sparse signature (0.57, against 0.085 periodic in the same gauge), at a cost near the boundary (test per Hamiltonian 0.872 against 0.940).
  - The fixing has the structure registered: each eigenvector is an inversion eigenstate about the chain centre, and the signature is symmetric under that inversion.
  - The *location* prediction was wrong. The learner reads mostly the two end sites, and the central bond second. The reversal symmetry predicted only that the signature is mirror-symmetric; it did not predict which mirror pair a tree prefers.
  - A plausible reason, not tested: an open end fixes the standing wave's offset by the boundary condition at that site, so the end amplitude is a simple function of φ(k), as the centre's is. The edge modes, 2% of the eigenvectors, are a second candidate. The original expectation for E6, an edge-localized signature, is what was found.
  - Recorded as a failed location prediction and a fired falsifier, not reinterpreted.


## E14

**E14: data topology (A6, H11).** Predictions registered 2026-12-29, before any persistence diagram was computed. The persistence diagrams are themselves the result, so no "facts" are computed beforehand. The predictions follow from the geometry (paper Appendix B).
- **Setup.**
  - Periodic SSH-1, L = 50, eigenvectors from `models.real_space_hamiltonian` and `numpy.linalg.eigh`. Only stated gauges are used: `random_rotation`, which is Haar O(2) inside each ±k pair, and `parity` about cell 0, which is deterministic with its sign fixed by its anchor. No solver default is used (see E6's machine check).
  - Wavenumber q = 7, band ε = +1. In each pair the *first* vector after the gauge is kept: one point per Hamiltonian or draw, so no artificial square of orthonormal partners appears.
  - Vietoris–Rips persistence with `ripser` 0.7.1 (pinned), Euclidean distance, dimensions 0 and 1.
- **Clouds.**
  - **C1 (one physical point).** Rays θ = 0.3 (W = 0) and θ = 1.2 (W = 1), (t1, t2) = (cos θ, sin θ); 400 draws of the gauge.
  - **C2 (all rays).** 720 rays θ_i = 2π(i + ½)/720; this avoids the gapless rays and t1 t2 = 0. One random-rotation draw per ray.
  - **C3 (the projector).** P = Σ_{E<0} v vᵀ (100 × 100, Frobenius distance) on the same 720 rays.
- **Theory.**
  - In C1, under random rotation, the kept vector is uniform on the great circle of the 2-D eigenspace, of radius 1. Vietoris–Rips H1 of a dense unit circle lives from about the sampling gap to √3 ≈ 1.73. Under parity, the cloud is one point.
  - In C2, under random rotation, the vectors fill the Clifford torus |z_A| = |z_B| = 1 in V_q. Both circles have radius 1/√2, so each H1 class should die near √3/√2 ≈ 1.22.
  - At q = 7 the gap never closes along the ray circle, so the eigenvectors depend continuously on (θ, gauge). The W = 0 and W = 1 stripes of the torus touch along Δ = k/2 + jπ/2, and there is no gap between the phases.
  - P is gauge-invariant. Where a ray crosses |t1| = |t2|, the occupied k = π state switches between two orthogonal vectors, so P jumps by a rank-2 change of Frobenius norm √2, whatever L. The smooth part changes little between neighbouring rays.
- **Predictions.**
  - **H1a (the gauge loop).** C1 under random rotation: exactly one H1 class with lifetime ≥ 1.5, and the second largest ≤ 0.1, for both rays. C1 under parity: no H1 class (a single point).
  - **H1b (the gauge torus).** C2 under random rotation: at least two H1 classes with lifetime ≥ 0.5.
  - **H0a (no phase separation per eigenvector).** C2 under random rotation: the smallest distance between a W = 0 and a W = 1 point is at most 2× the median nearest-neighbour distance.
  - **H0b (P separates the phases).** C3: that ratio is ≥ 5, and the smallest inter-phase distance lies in [1.35, 1.6] (√2 plus a small smooth part).
- **Falsifier for A6 as stated:** a persistent H1 class (lifetime ≥ 0.5) in C1 under parity, or H0a failing (per-eigenvector clouds separate the phases at q ≠ 0, π).
- **Reported, not scored:**
  - all diagrams;
  - C2 under parity (its sign convention can cut the base loop, so not scored);
  - q = 25 (k = π, nondegenerate);
  - timings.
- **Script:** `experiments/e14_topology.py`. Results go to `results/e14/`. The smoke test (scratch) is for timings only.
- **Implementation (2026-12-29, before the full run).**
  - Dependency added: `ripser==0.7.1` (with `persim` 0.4.3); numpy, scipy and scikit-learn are unchanged.
  - The ±k pair is found as the two eigenvalues within 1e-8 of |h(k_7)|.
  - q = 25 (reported) uses the band +1 state with its sign fixed by site 0, a stated rule.
  - Scoring is in the script, written before the run.
  - Smoke test: 40 draws, 72 rays, in scratch, then deleted; under 1 s. Only the timing and the output keys were looked at.

**E14 results (2026-12-29; `results/e14/results.json`; 11 s; scored by the script as registered).** H1a, H1b, H0a and H0b pass; the falsifier did not fire.

| Clause | Registered | Result | |
|---|---|---|---|
| H1a | C1 random rotation: one H1 class ≥ 1.5, second ≤ 0.1; parity: none | lifetimes 1.643 (W = 0) and 1.651 (W = 1), no second class; parity: 1 distinct point, no class | pass |
| H1b | C2 random rotation: ≥ 2 H1 classes ≥ 0.5 | 1.009, 0.985 (next 0.307) | pass |
| H0a | C2 random rotation: inter-phase / median-NN ≤ 2 | 0.017 / 0.068 = 0.25 | pass |
| H0b | C3: ratio ≥ 5; smallest inter-phase distance in [1.35, 1.6] | 36; 1.4247 (√2 = 1.4142) | pass |

- **Reported.**
  - C1: the H1 death is close to the circle's √3 (birth about 0.08). C2: about 1.2 minus birth about 0.2.
  - C3 has exactly three finite H0 deaths at 1.4247. The ray circle crosses |t1| = |t2| four times, so P forms four arcs joined by √2 jumps.
  - C3 also has one large H1 class (lifetime 7.04). P(θ + π) = I − P(θ), so the four arcs close into a loop over the ray circle: the parametrization, not the gauge.
  - C2 under parity: no H1 class (the sign convention cuts the base loop, as noted at registration) and ratio 0.61.
  - q = 25: the band +1 states coincide between the phases (distance 3e-15), so at k = π they carry no information on W.
- **Reading (A6).**
  - The shape of the eigenvector cloud is the shape of the gauge orbit: one loop at a physical point, a torus over the ray circle. A stated rule collapses the loop to a point.
  - Per-eigenvector clouds do not separate the phases (they touch, ratio 0.25). The gauge-invariant projector does, by the √2 jump of the k = π state. Its remaining loop is the parametrization.
  - Topological data analysis of the inputs measures the gauge and the parametrization, and sees the transition only in invariant coordinates.


## E8

**E8: SSH-2 on our own generator (H7, appendix).** Facts and predictions registered 2026-12-30, before any learner run on these data. The scope is cut to fit arXiv v1: the gauge picture (E1), translation covariance and the information limit (A8). E3 and E9 on SSH-2 are dropped.
- **Facts** (`experiments/e8_facts.py`, `results/e8/facts.json`, no learner):
  - Data: `data/ssh2_L50_periodic_numpy_g81`, regenerated here. There are 6380 gapped points with W = −1, 0, 1, 2: 1300, 1890, 1890, 1300. The protocol (paper's SSH-2: forest of 25 trees, 50/50 split, gap test rule) gives a test set of 1014 and a pool of 5366. The prior majority is 0.296.
  - *Per-eigenvector information limit.* An eigenvector of the ±k pair (k ≠ 0, π) fixes only the direction of h(k) up to sign. That is one linear equation in (t1, t2), Im(h̄₀ h(t)) = 0, the same in every gauge. The k = 0, π states carry nothing.
  - The Bayes ceiling per eigenvector under a uniform prior on the square is 0.550. This is the mean majority-phase fraction along that line, 0.560, from 400 random points × 24 wavenumbers; the quartiles are 0.50 and 0.60.
  - The projector reads h(k)/|h| on the 50 k points. Its discrete winding equals W on 96.6% of gapped points: the gap closes at k = ±2π/3, off the grid.
  - *Known before registration* (2026-11-23 scratch checks, old point split, parity cell 0, 1–3 rounds): val eig 0.567, val ham 0.78. This is consistent with the ceiling.
- **Protocol.**
  - `e0_reproduce.py --model ssh2 --features X --rounds 5 --jobs 5`, with the paper's SSH-2 protocol as in E0.
  - Gauges (stated rules, derived with `derive_gauge.py`): parity about cell 0, parity about cell 10, random rotation (seed 0). Solver defaults are not used, because of the machine-check difference (E6).
- **Predictions.**
  - **S1 (the signature follows the gauge).** Top-6 importance share ≥ 0.30 under parity cell 0, and ≤ 0.15 under random rotation.
  - **S2 (translation covariance).** The signature under parity cell 10 equals the cell-0 one shifted by 20 sites: cosine ≥ 0.9 after the roll. Without the roll the cosine is lower by ≥ 0.2.
  - **S3 (information limit, A8).** Per-eigenvector validation accuracy lies in [0.45, 0.65] for every gauge. The ceiling is 0.55; the validation set lies away from the boundary, hence the upper slack.
- **Falsifier for H7:** S1 or S2 fails, i.e. the SSH-2 signature does not follow the gauge.
- **Reported, not scored:**
  - per-Hamiltonian validation and test accuracy;
  - top sites;
  - timings.
- **Implementation (2026-12-30, before the full run).**
  - The gauge variants were derived and checked: max |Hv − Ev| ≤ 3.7e-15.
  - Scoring script: `experiments/e8_score.py`. Results go to `results/e8/<dataset>/X/`.
  - Smoke test: 1 round under parity cell 0, in scratch, then deleted. It took 2 min 20 s on one core; only the timing and the file structure were looked at.

**E8 results (2026-12-30).** Sources: `results/e8/summary.json`. 5 rounds per gauge, about 10 min with the gauges run in parallel. S3 passes, S2's roll test passes, and S1 (parity) and S2's gap fail: **the falsifier fired by the letter.**

| Clause | Registered | Result | |
|---|---|---|---|
| S1 | top-6 share ≥ 0.30 under parity cell 0; ≤ 0.15 under random rotation | 0.158 (top sites 2, 0, 98, 4, 50, 6); 0.063 | fail / pass |
| S2 | cosine after the 20-site roll ≥ 0.9, at least 0.2 above unrolled | 0.999 rolled against 0.876 unrolled (gap 0.12); the top sites move by exactly 20 (22, 20, 18, 24, 26, 70) | pass / fail |
| S3 | eig val in [0.45, 0.65] for every gauge | 0.566, 0.566, 0.619 | pass |

- **Reported.**
  - Per-Hamiltonian val / test: parity 0.778 / 0.697 (cell 10: 0.779 / 0.699); random rotation 0.796 / 0.654.
  - Test eig: 0.474 (parity) and 0.408 (random rotation); the test baseline is 0.303.
- **Post hoc** (`experiments/e8_posthoc.py`, `results/e8/posthoc_sublattice.json`; not registered). The parity signature puts 74% of its weight on the A sublattice, a translation-invariant background. That background is what kept the top-6 share low and the unrolled cosine high. After removing the per-sublattice mean, the rolled cosine is 0.991 and the unrolled one −0.20. Random rotation stays flat: relative std 0.024, A share 0.50.
- **Reading (H7).**
  - The gauge picture carries over in the sense that matters: the parity signature is tied to the parity centre and moves with it exactly, and random rotation flattens it.
  - The registered thresholds assumed SSH-1's sparse signature. In SSH-2 the parity signature is a sublattice background plus a sparse part near the centre (sites 0, 2, 4, 98 and the antipode 50).
  - Per-eigenvector accuracy sits near the ceiling of 0.55 in every gauge: the information limit (A8). Random rotation scores higher on validation (0.619) but lower on test (0.408).
  - H7 is partly supported; S1 and the S2 gap are reported as failed.


## E8b

**E8b: SSH-2 invariants and projector (E3 and E9 on SSH-2, H7 and A8).** Facts and predictions registered 2026-12-30, before any learner run.
- **Facts** (`experiments/e8b_facts.py`, `results/e8b/facts.json`, no learner):
  - The bilinears (c, p, q) of each eigenvector agree between the parity-cell-0 and random-rotation copies except on 0.15% of eigenvectors. Those lie in 170 Hamiltonians with accidental degeneracies across wavenumbers.
  - The projector's A–B block is translation invariant to 7e-16, so the 50 cell rows are identical copies.
  - Dominant range: argmax_r |Σ_n P(A_n, B_{n+r})| gives W ≈ −r (r = −2, −1, 0, 1 → W = 2, 1, 0, −1). This rule is right on 0.689 of gapped points.
  - The discrete winding of h/|h|, reconstructed from P on the 50 k points, equals W on every gapped point (pool and test 1.000).
  - **Correction to the E8 facts:** the 96.6% there is the agreement of `models.winding_numeric` (the paper's numerical formula) with W, not the projector's winding.
- **Protocol.**
  - The paper's SSH-2 protocol: a 25-tree forest on half the pool, test set the 1014 smallest-gap points, split by point.
  - The training draw per round is that of `e0_reproduce.py` (rng [seed, r]). 5 rounds. Script: `experiments/e8b_ssh2.py`.
- **Part I (per eigenvector, the E3 analogue).** Input: (c, p, q) of each eigenvector, from the parity and the random-rotation copies. The Hamiltonian vote is as in E0.
  - **I1.** Eig val ≥ 0.60, i.e. at least the best raw-input gauge in E8 (0.619) minus 0.02, and ≤ 0.70.
  - **I2.** The parity and random-rotation runs agree within 0.005 in eig val and ham val.
  - **I3.** Ham val ≥ 0.78 (E8 parity).
- **Part II (per Hamiltonian, the E9 analogue).** Input: the cell-0 row P(A_0, B_r), r = 0..49. The rows are copies, so the full block would only split importances arbitrarily over cells.
  - **II1.** Val ≥ 0.95.
  - **II2.** The importance share on the hopping ranges r ∈ {−2, −1, 0, 1} is ≥ 0.6.
- **Falsifier:** I2 or II1 fails.
- **Reported, not scored:**
  - test accuracies;
  - range signature;
  - the dominant-range rule on each set;
  - control: a forest on the raw (t1, t2).
- **Implementation (2026-12-30, before the full run).**
  - The script reuses `ensembling.make_classifier` and e0's training draw. Scoring is in the script.
  - Smoke test: 1 round in scratch, then deleted. It took 12 s; only the timing and the output keys were looked at.

**E8b results (2026-12-30).** Sources: `results/e8b/results.json`; 5 rounds, 50 s. I2 and II1 pass; I1, I3 and II2 fail. **The falsifier did not fire.**

| Clause | Registered | Result | |
|---|---|---|---|
| I1 | invariant forest eig val in [0.60, 0.70] | 0.563 (parity), 0.563 (random rotation) | fail |
| I2 | the two gauges agree within 0.005 | Δ eig val 0.0003, Δ ham val 0.0005 | pass |
| I3 | ham val ≥ 0.78 | 0.7802, 0.7796 | fail by 0.0004 (random rotation) |
| II1 | projector-row forest val ≥ 0.95 | 1.000 | pass |
| II2 | share on r ∈ {−2, −1, 0, 1} ≥ 0.6 | 0.41; top ranges 1, −2, 0, 2, −3, −1 | fail |

- **Reported.**
  - Invariant forest: test eig 0.457 / 0.458, ham 0.696 / 0.700. The importances of (c, p, q) are 0.17, 0.42, 0.41.
  - Projector forest: test 0.960. The control forest on (t1, t2) gets val 0.998 and test 0.865, so the invariant projector generalizes to the boundary better than the parameters themselves.
  - Dominant-range rule: pool 0.665, test 0.811.
- **Post hoc** (`experiments/e8b_posthoc.py`, `results/e8b/posthoc_raw_vs_invariants.json`; round 0; not registered). I1 failed because the raw random-rotation forest of E8 (eig val 0.619) beats the invariant forest (0.563) on validation, although (c, p, q) fix everything one eigenvector carries: |k| and φ(k) mod π.
  - The gain is uniform over wavenumbers: about +0.05 at every q ≠ 0, π, and none at k = 0, π (0.32 vs 0.31).
  - Both forests do better when more of a point's grid neighbours are in training: raw 0.584 → 0.63, invariants 0.549 → 0.57.
  - On test the order reverses: 0.408 vs 0.458.
  - Reading, not verified: the 0.55 ceiling assumes a continuous prior. On the discrete grid a forest can interpolate from training neighbours, and how well it does so depends on the representation, not on the information. That is a learner effect (A3), not a gauge effect.
- **Reading (H7, A8).**
  - The invariant learner is gauge-independent to 5e-4 (I2), as the theory requires. Per eigenvector it stays near the information limit, and the vote gives 0.78.
  - The gauge-invariant projector, one input per Hamiltonian, classifies the validation set perfectly and the near-boundary test set at 0.96, better than the raw parameters (0.87).
  - Its importance spreads beyond the hopping ranges (II2 failed): h/|h| has Fourier tails at |r| = 2, 3.


## E8c

**E8c: is the raw-versus-invariant gap on SSH-2 interpolation? (A3, A8)** Registered 2026-12-30, before any learner run. Question left open by E8b's post hoc: the raw random-rotation forest beats the invariant forest on validation per eigenvector (0.619 vs 0.563), although (c, p, q) carry all the information of one eigenvector. Reading to test: interpolation from grid neighbours in training.
- **Facts** (`experiments/e8c_facts.py`, `results/e8c/facts.json`, no learner). The pool is split by holding out whole b × b blocks of grid points (`experiments/e8c_split.py`, block offset drawn per round, about half the pool in training). The distance from a validation point to the nearest training point, in grid units:

  | b | median | mean | share at distance 1 | W composition (−1, 0, 1, 2) |
  |---|---|---|---|---|
  | 1 (point split, as E8 / E8b) | 1 | 1.03 | 0.93 | 0.18, 0.32, 0.31, 0.19 |
  | 3 | 1 | 1.53 | 0.54 | 0.19, 0.30, 0.33, 0.18 |
  | 9 | 3 | 3.39 | 0.21 | 0.19, 0.29, 0.36, 0.16 |

- **Protocol.**
  - Forests as in E8: 25 trees, the paper's SSH-2 classifier.
  - Inputs: raw eigenvectors (random-rotation copy) and the bilinears (c, p, q) of the same copy.
  - Splits b = 1, 3, 9, 5 rounds each. The test set (1014) is unchanged.
  - Script: `experiments/e8c_block.py`.
- **Predictions** (gap = raw − invariant eig val, mean over rounds):
  - **G1.** gap(b = 1) ≥ 0.03, reproducing E8b.
  - **G2 (interpolation).** gap(b = 9) ≤ 0.4 × gap(b = 1).
  - **G3.** From b = 1 to b = 9, raw eig val falls by at least 0.03 more than invariant eig val.
- **Falsifier of the interpolation reading:** gap(b = 9) ≥ 0.8 × gap(b = 1), or gap(b = 9) ≥ 0.04.
- **Reported, not scored:**
  - b = 3;
  - per-Hamiltonian accuracies;
  - test accuracies.
- **Caveat stated in advance:** the block draws shift the validation composition slightly toward W = 1 at b = 9. The gap compares two inputs on the same validation set, so this affects both.
- **Implementation (2026-12-30, before the full run).**
  - b = 1 uses the same training draw as e0 / E8b.
  - Scoring is `e8c_block.py --score`, written before the run.
  - Smoke test: b = 9, 1 round, in scratch, then deleted. It took 44 s with 4 jobs; only the timing and the file structure were looked at.

**E8c results (2026-12-30).** Sources: `results/e8c/block{1,3,9}.json`, `summary.json`. G1 passes, G2 fails, G3 fails narrowly, and **the falsifier did not fire**: an intermediate result.

| Split | raw eig val | invariant eig val | gap | raw / inv ham val | raw / inv eig test |
|---|---|---|---|---|---|
| b = 1 | 0.619 | 0.563 | 0.056 | 0.796 / 0.780 | 0.408 / 0.458 |
| b = 3 | 0.607 | 0.555 | 0.052 | 0.783 / 0.766 | 0.409 / 0.457 |
| b = 9 | 0.563 | 0.533 | 0.030 | 0.729 / 0.731 | 0.411 / 0.452 |

- **Scores.**
  - G1: gap(1) = 0.056 ≥ 0.03, pass.
  - G2: gap(9) = 0.030, which is 0.53 × gap(1), above the registered 0.4: fail.
  - G3: raw falls by 0.056 and the invariants by 0.030, a difference of 0.026 < 0.03: fail.
  - Falsifier: gap(9) is below both 0.8 × gap(1) = 0.045 and 0.04, so it did not fire.
- **Reading.**
  - The gap shrinks with distance from training: by 8% at b = 3 and by 47% at b = 9. Raw accuracy falls about twice as fast as invariant accuracy.
  - Per Hamiltonian the two inputs are equal at b = 9 (0.729 vs 0.731). On the near-boundary test set the invariants are better at every b.
  - So interpolation from training neighbours accounts for about half of the per-eigenvector gap at b = 9. That is a learner effect that favours the raw representation.
  - The rest, 0.03, is not explained. At b = 9, 21% of validation points still have a training neighbour at distance 1, so part of it may be residual adjacency. This was not tested further.
  - The reading registered in E8b is partly supported, not confirmed.


## E8d

**E8d: the SSH-2 raw-versus-invariant gap by distance to training (closes E8c).** Registered 2026-12-30, before the rerun. E8c left a gap of 0.030 at b = 9, when 21% of validation points still have a training neighbour at distance 1.
- **Protocol.**
  - Rerun E8c (same seeds, splits and forests) with `--save`, which stores per round the validation indices and each validation Hamiltonian's per-eigenvector accuracy for raw and invariant inputs.
  - For every validation point, d is its distance to the nearest training point in grid units. The gap is computed in three bins: d = 1, 1 < d < 2 (√2), and d ≥ 2.
  - Scored on b = 9 (pooled over its 5 rounds). The other splits are reported.
  - Check: the rerun reproduces `results/e8c/block*.json` exactly.
- **Predictions.**
  - **D1.** b = 9, d ≥ 2: gap ≤ 0.015.
  - **D2.** b = 9: gap(d = 1) ≥ 0.04, and gap(d = 1) > gap(√2) > gap(d ≥ 2).
- **Falsifier of "interpolation explains the gap":** b = 9, gap(d ≥ 2) ≥ 0.025.
- **Reported, not scored:**
  - the counts per bin;
  - the bins for b = 1 and 3;
  - the same bins per Hamiltonian.
- **Implementation (2026-12-30, before the rerun).**
  - `e8c_block.py --save` writes `block{b}_val.npz`. Analysis and scoring: `experiments/e8d_distance.py`, which also checks the rerun's splits and its reproduction of E8c.
  - Smoke test: b = 9, 1 round, in scratch, then deleted. It took 41 s; only the timing and the saved keys were looked at.

**E8d results (2026-12-30).** Sources: `results/e8d/summary.json`, `block{1,3,9}.json`, `block{b}_val.npz`. The rerun reproduces E8c exactly for b = 1, 3 and 9. D1 and D2 fail, and **the falsifier fired: interpolation from nearby training points does not explain the remaining gap.**

| b = 9 bin | n (val points × rounds) | raw eig | inv eig | gap eig | gap ham |
|---|---|---|---|---|---|
| d = 1 | 2828 | 0.625 | 0.585 | 0.040 | 0.002 |
| d = √2 | 152 | 0.509 | 0.520 | −0.010 | −0.013 |
| d ≥ 2 | 10570 | 0.548 | 0.520 | 0.028 | −0.002 |

- **Scores.**
  - D1: gap(d ≥ 2) = 0.028 > 0.015, fail.
  - D2: gap(d = 1) = 0.0397 < 0.04, and not monotone (the √2 bin is small and negative): fail.
  - Falsifier: 0.028 ≥ 0.025, fired.
- **Reported.**
  - b = 1, gap by bin: d = 1 0.058, d = √2 0.044, d ≥ 2 0.026 (n = 83).
  - b = 3, gap by bin: 0.057, 0.034, 0.048.
  - Per Hamiltonian the gaps lie within ±0.04 in every bin and are near zero for the large bins.
- **Reading.**
  - Points 2–5 grid spacings from any training point keep a raw advantage of 0.028 per eigenvector, so the advantage is not a nearest-neighbour effect.
  - The shrinkage seen in E8c (0.056 → 0.030) comes from the block design as a whole. Even adjacent points have a smaller gap under b = 9 (0.040) than under b = 1 (0.058). That is consistent with the training set's layout mattering (blocks cover fewer distinct regions of the phase diagram), but this was not tested.
  - The E8b reading ("interpolation on the grid") is rejected for the remaining 0.03. A raw advantage per eigenvector of about 0.03 survives far from training, while per Hamiltonian the inputs are equal.
  - Its source is open. Information beyond (c, p, q) is excluded by the theory. A candidate is the learner's geometry: axis-aligned splits on 100 raw coordinates against 3 nonlinear invariants (A3). This is not tested.


## Hypotheses

The hypotheses and their falsifiers, with the revisions dated in each row.

| ID | Claim (with dated revisions) | Test | Falsified if |
|---|---|---|---|
| H1 | Each eigenvector encodes φ(k) = arg h(k) locally, in every unit cell, in any gauge. E3 (2026-12-01): holds for any two neighbouring cells (gauge-invariant bilinears c, p, q; exact on every k != 0, pi eigenvector); one cell does not suffice | E3: accuracy from a single cell's A/B pair, in several gauges | Single-cell accuracy near the majority baseline |
| H2 | Eigenvector ensembling is an implicit discretized winding (Zak phase) computation. Failed 2026-11-26 (E4-P1): the vote transition does not sharpen with L (width ratio 110/50 0.92–0.93; discretized winding 0.11); every k != 0, pi eigenvector determines W on its own (t2/t1 = sin phi / sin(k − phi)) and the vote averages these estimates | E4: vote fraction vs discretized Zak phase / partial winding | Votes uncorrelated with the BZ-resolved phase |
| H3 | Peak locations are gauge-dependent; the gauge average is flat under periodic boundaries. E9 (2026-12-02): a gauge-invariant input (the projector P) gives no position peaks, clean or disordered (largest cell share 0.029–0.049, uniform 0.02); its weight is on bond range r = 0, 1 | E1 at full protocol; E2 gauge average | A gauge-invariant input still gives peaks |
| H4 | Sparsity requires a gauge that is consistent across the dataset; any consistent gauge gives a sparse signature. Revised 2026-11-25 after E7a (the original form failed): consistency is necessary but not sufficient; a sparse signature needs a local rule (a k-independent anchor site or inversion centre, beta = const − kc); a consistent nonlocal rule (weak disorder: beta(k) set by the pattern's 2k Fourier phases) gives a broad but accurate signature | E2: sparsity across 4–5 principled gauges vs random; E7a; a test of the revised form: smooth-in-k gauges that are consistent but nonlocal | A consistent local gauge yields a broad profile, or a consistent nonlocal one a sparse profile |
| H5 | The signature's dependence on the origin follows the e^{ikm} transformation of Bloch phases, as the Zak phase does | T2 + E5: predicted vs measured signature under controlled gauge families | Measured signature does not follow the prediction |
| H6 | With open boundaries or disorder, a basis-independent signature appears, localized near edges or domain walls. E7a/E9: with disorder the eigenvector signature is broad (solver-independent once signs are neutralized); P gives the bond-range signature without position peaks (A4) | E6, E7 | No size-stable structure beyond noise |
| H7 | The same picture holds for SSH-2 (appendix, our own generator; the original data are unavailable), including the role of the extra harmonics of h(k) | E8 | SSH-2 signatures not explained by the gauge picture |
| H8 | Method independence (A1, A2): impurity, permutation, TreeSHAP and gradient attributions all transform with the gauge as the rule predicts, are flat under random gauges, and agree on the physical rule for gauge-invariant inputs (P); for a differentiable learner the input gradient on the data has a vanishing fibre component. E12a (2026-12-16): holds for the tree methods on the average over training draws (M1, M3; P agreement >= 0.999 where defined); single trees are sparse under random rotation (M2); forest permutation importance undefined on P (M5). E12b (2026-12-19): gradient fibre fraction <= 0.007 for nets trained gauge-independently, 0.16–0.50 for gauge-dependent ones (N3); but 80–95% of |g|² is normal to the data torus, and elementwise IG does not agree across seeds under random rotation (N7 fails) | E12, T8 | A method gives sparse, gauge-invariant position peaks on gauge-dependent inputs, or methods disagree on P |
| H9 | Off-manifold attributions (A5; tested as learner dependence, E12a M4, after T8): interventional SHAP and permutation importance credit features differently from on-manifold attributions, and the on-manifold ones are closer to the exact rule. E12a M4 (2026-12-16): holds; on-manifold profiles coincide across learners and with the exact label, off-manifold ones differ between tree and forest | E12 | No difference, or the off-manifold attributions are closer |
| H10 | Generality (A1–A4, A8 on QWZ): consistent gauges give sparse signatures that move with the rule, random U(1) / U(d) gauges flat ones; learners on P follow the local Chern marker's locality; the learners stay below the marker rule under disorder. Revised at the E13 registration (2026-12-20): flatness needs a translation-invariant gauge law, not just a random phase (Q7, Q8); per-eigenvector accuracy is capped by the unit (Q1–Q3); disorder moves to E13c | E13, T7 | Any of these fails on QWZ |
| H12 | Attention (A1, A3, A5; tests revised at the E12b registration, 2026-12-05: N2, N3, N6): with absolute positions and a consistent local gauge, attention concentrates on the cells of the tree signatures (cell c, L/2) and flattens under random rotation; with circular relative positions it shows no cell preference in any gauge; where attention and integrated gradients disagree, the ground truth decides, and attention is not reliably the closer one. E12b (2026-12-19): attention does not follow the tree cells in parity 0 (N6a) and is nearly flat under random rotation (max share 0.030, N6b fails narrowly); attention and |on-manifold IG| agree over cells in every gauge (Spearman 0.89–0.93, N6c falsified), random rotation included, so their agreement reflects the model, not the data | E12b | Attention peaks survive random rotation with absolute positions, or the equivariant model shows cell peaks |
| H13 | Gauge-handling routes for neural nets (A4): augmentation with random gauges, an equivariant architecture and invariant inputs reach similar validation accuracy, but augmentation needs more data and its attributions keep a gauge-dependent residue that the other two lack. E12b (2026-12-19): all three routes transfer under rotation (N2) and have fibre fraction <= 0.004; augmentation's residue exceeds the equivariant net's (0.004 vs 0.0005); at 10% the augmented MLP matches the MLP trained under random rotation (validation per eigenvector 0.941 vs 0.936); augmentation was not run at other sizes, so sample efficiency is untested. E13b (2026-12-24, QWZ): at equal data augmentation beats training on random gauges (0.575 vs 0.534 per eigenvector, fibre share 0.13 vs 0.55) when the invariant is hard to learn | E12b | Augmented attributions flat and as sample-efficient as the others, or invariant inputs clearly worse |
| H14 | Readable rule (A2): an MLP on H learns approximately the summed rule mean ln\|t2\| − mean ln\|t1\| (uniform first-layer weights across cells, decision surface at Lambda = 0); hidden layers of nets on gauge-dependent X carry the fibre coordinates early and drop them by the last layer. E12b (2026-12-19): both parts fail. The H net at delta = 2 reaches 0.94 without the summed-log rule (N5; it overfits within one epoch). MLPs keep the fibre coordinate decodable at the last hidden layer (R² 0.91) while their output ignores it (N4) | E12b | No approximation to the summed rule; fibre coordinates as decodable at the last layer as at the first |
| H16 | Beyond physics (A1–A5 on graphs, E17): with Laplacian eigenvector positional encodings, attributions in the solver's gauge follow its sign and basis conventions (covariant under the gauge group, flat under random signs and bases with accuracy kept); nets trained gauge-independently (augmentation, sign-invariant architecture, invariant spectral features) have no gradient along the gauge orbit; the refinements found on SSH-1 (replicates, use vs content, method agreement, on-manifold paths) hold | E17 | Attributions on gauge-dependent encodings are gauge-invariant and sparse, or the gauge-independent routes keep a large orbit gradient |
| H15 | Positive control: a CNN on h(k) in momentum space (Zhang, Shen & Zhai 2018) learns W, and the attribution methods of E12 recover the winding formula (weight on d phi / dk). Revised 2026-12-29 (E15 registration): on SSH-1 data the learner reads the TRIM points (Zhang et al.'s own result), and in the general chiral class it computes the winding; attributions are scored against the rule identified by behaviour on conflict inputs, and against ideal-rule attributions, not against the density | E15 | Methods fail on an input without gauge freedom and with a known formula; then their failures on X are not evidence about the gauge |
| H11 | Data topology (A6): persistent homology finds the gauge loop (H1 at one physical point under random rotation) and no separation of the phases in H0 per eigenvector at k != 0, pi | E14 | A persistent H1 class in a consistent gauge, or H0 separating the phases per eigenvector |
