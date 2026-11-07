# EL project handover (read this first)

Owner: Pradyun Venkateshan (RVCE, Mechatronics & IIoT EL, Phase-I). He is very sensitive to errors.
Project: "Experimental Validation of Sparse-Sensor Aerodynamic State Reconstruction Using a Physics and ML-Informed Digital Twin".
Goal: reconstruct the full airfoil Cp from sparse pressure taps, estimate CL/CD/CM, find the minimum number and placement of taps for a target accuracy, validate on withheld taps and the force balance.
Phase 2 needs about 80% of the project done: a ready ML model plus an offline digital twin on at least one tunnel foil.

## Working rules (the user's standing rules)
- Plan every stage first, get confirmation, then do ONE stage at a time. Do not hand over later steps early.
- Setup/how-to steps: short, but every click/command explicit. Plain words, no jargon.
- Code: always give the COMPLETE updated script, never "find and replace" edits. Do not add new script files for convenience: fold into an existing script, or replace it and say which old file to delete. Give a ~5-line summary of what each script does.
- Windows + PowerShell, venv `.venv`. Use `py`, not `python`.
- Verify numbers and test parsers on real file excerpts BEFORE sending. Print what a script skipped; never drop data silently.
- Never invent facts. Say what is verified and what is not. Keep replies short (lowest tokens, highest code quality).
- Do not delete, move or overwrite user files without asking. Keep old `gen_airfoils.py` (the NACA maker).

## Tunnel and hardware (from the user)
- Test section 600x600 mm, foils 150 mm chord, mounted wall to wall (no tips, so no induced angle of attack; only a fitted alpha offset alpha0 in twin calibration, stated as a "2D, wall-to-wall" assumption).
- Taps: user said 22 top and 11 bottom; a photo of a Cp table showed 26. UNRESOLVED, user to check the physical foil.
- Only 2 foils accessible now (cambered and uncambered slab); 4 exist. Turbulence level, trailing-edge thickness, tap map, hardware: unknown.

## Current stage
Train the ML model on XFOIL-simulated data. Experimental data is parked.
- ASPIRE Cp data: converted (data\aspire_cp.csv via aspire_to_csv.py), parked. Later used for training/tuning only; never a reported test (tuning holdout by source report).
- Real test = the user's own tunnel foils. XFOIL held-out airfoils = simulated test.
- UIUC LSAT measured forces: used to measure XFOIL error and to test CL/CD/CM outputs. They CANNOT train Cp (forces do not determine Cp).
- Professor suggested extracting everything from the UIUC CL/CD/CM database and deriving Cp; we explained why not (Cp is not recoverable from forces; ~100 tested airfoils vs thousands needed; coordinates alone give Cp via XFOIL/panel method).

## Files (folder el_project)
Scripts: fetch_airfoils.py, gen_airfoils.py (NACA maker, keep), xfoil_core.py, run_test.py, run_full.py, aspire_to_csv.py, merge_airfoils.py, gen_new_airfoils.py, lsat_to_csv.py.
Data: data\airfoils_uiuc (1,665 .dat), data\airfoils_gen (5,600 .dat: 2,000 NACA + OLD copies of new families; to be replaced by merge), data\airfoils_new\<family>\, data\xfoil_out\dataset_uiuc.npz and coefficients_uiuc.csv, data\aspire_cp.csv, data\lsat\ (vol1..vol6, stec8 unzipped), data\lsat_measured.csv, data\lsat_summary.csv, data\lsat_names.csv, data\coord_entries.txt.
XFOIL set: 325,305 converged cases (airfoil, Re, alpha) with CL, CD, CM and Cp (N,100) on xg (50 positions per surface). Settings: Mach 0, viscous, Ncrit 9, alpha -5..30 step 0.5, Re 1e5, 2e5, 3e5, 5e5, about 70% converge, stall filter. Only UIUC airfoils have been run so far.

## gen_new_airfoils.py (shape families)
Families: Joukowski, ellipse, plate, CST, G2Aero subset (NACA 4-digit come from gen_airfoils.py). Latest = "final6" (adds UIUC_CROSS_TOL overlap tolerance). CHECK that the file in the folder contains `UIUC_CROSS_TOL`; if not, it is an older version and must be replaced. Last run the user showed was the older final5. final6 has NOT been run; its output (implausible UIUC count expected ~3, closest G2Aero distance >= 0.001) must be checked. Only after that run merge_airfoils.py. Then do the per-family XFOIL test (check xfoil_core.py for PANE) before the full run.
Chosen ranges (reasons are in the script, the survey doc and the methodology doc): camber <= 0.09, thickness <= 0.25, plates 0.5-4.5% thick (nose ratio 5, tail ratio 10), ellipse t 5-25%, Joukowski t 5-20% (no published range), CST 8 coefficients per side fitted to training UIUC, 20% hash holdout, near-copy filter RMS 0.001. Defaults not yet vetoed by the user: plates 50% flat, 200 points per surface, te-gap 0.
Group 2 shapes (circle, wedges, blunt bodies) deferred; XFOIL unreliable there.

## LSAT measured data (state)
- lsat_to_csv.py reads .txt and .dat under data\lsat: 274 files, 73,548 rows, 180 airfoil names, Re (average) 20,100-512,500, alpha -10.7..28.3, Cm on all lift rows. Lift sweeps go up then down (column sweep = up/down).
- is_clean rule: comment starts with "clean", no trip/gurney/vortex/covering, all flap angles 0. 35,379 clean rows, 93 clean names. Vol6 is flapped-wing set; flap 0 models still have a hinge line (decision pending: keep but label).
- Lift and drag runs at the same nominal Re have different average Re (e.g. 39,617 vs 40,024): pair by nominal Re.
- Not yet read: stec8 (different layout: short header then alpha, Cl; has .COR coordinate files).
- Coordinates: COORD01-03.TXT hold joined coordinate files (:::: name :::: then title and x y pairs, upper TE -> LE -> lower TE) with .dap, .dat and sm.dat entries. MEANING OF .dap vs .dat IS UNVERIFIED (README does not say). Hypothesis: .dap = tested model as built; model letter in measured data (tag) matches the .dap suffix (e.g. SD7037 tag B -> sd7037b.dap). Check by comparing .dap and .dat shapes and reading DATA03.PDF / MANIFEST.TXT.
- Preview match of 115 clean (volume, airfoil, tag): 70 via .dap, 1 via .dat, 19 via UIUC database, ~25 unmatched (about 9 are naming only). Truly missing coordinates: S822, S823, S834, SH3055, AG40d-02r, NACA 43012A, W1011/W1015 (S822, S823 are not in the UIUC database).
- Licence: README says data is under GNU GPL, coordinates are NOT under the GPL; must reference the volume (Selig et al., Summary of Low-Speed Airfoil Data, Vols 1-6) and include licence/manifesto when distributing.
- Next steps: (1) settle .dap meaning, (2) script to cut each tested model out of COORD files into data\lsat_coords, (3) review table data\lsat_airfoil_map.csv with source for every airfoil, (4) run XFOIL at each test's actual Re, (5) compare CL/CD/CM by Re and alpha range (pre/post stall), Ncrit sensitivity (4, 12), (6) read Cm reference point, tunnel corrections and turbulence from the books.

## ML plan (proposed, not built)
Baselines: gappy POD with random and QR-pivot taps. Main: set-based network taking (x, surface, Cp) of the available taps, predicting Cp at any x; physics terms (integrated Cp must match CL/CM), GP residual, ensemble uncertainty, sim-to-real fine-tuning. Virtual taps are chosen from the stored Cp curve with a new random subset each sample; add noise; restrict to real tap positions at the sim-to-real stage. Open: whether Re and coordinates are inputs; how CD is predicted (pressure integration gives only pressure drag). Splits A-G proposed (B = near-duplicate-safe headline). Digital twin = trained model + calibration (alpha0) returning Cp, forces and uncertainty, validated on withheld taps and the force balance.
Other databases (AirfRANS, UniFoil, Zenodo panel-method Cp) checked: none match Re 1e5-5e5 with Cp; keep XFOIL as main training set.

## Lessons (mistakes already made)
Wrong airfoil count once; stale outputs; parser bugs from assuming one file layout; claimed Vol 1-2 had no Cm (wrong). Always read a format before writing its parser.

## UPDATE 06-07 Nov 2026 (verified on disk; supersedes any older line above that disagrees)
Done and verified:
- gen_new_airfoils.py final6 was run 06-11 (3 implausible UIUC files: 30p-30n, fx79w660a, naca1; closest G2Aero shape to a held-out airfoil 0.0010). merge_airfoils.py then ran: data\airfoils_gen = 2,000 NACA + 3,600 new = 5,600. Old copies backed up in data\airfoils_gen_old_29oct (3,600). run_pod.py does not exist (removed from the list above).
- xfoil_core.py REWRITTEN 07-11: one continuous XFOIL session upward 0 -> 30 deg and one downward 0 -> -5 deg (old: cold start at -5 deg, then chunks; lost many cases). 180 s limit per session; converged angles are kept on timeout (last one dropped). Checked: recovers plate_0220 59/71 and g2aero_0002 57/71 (old code 15 and 0).
- run_test.py REPLACED: per-family test (thinnest, thickest, most cambered + random, 4 per family x 4 Re = 96 cases, writes data\xfoil_out\test\family_test.csv only).
- gen_new_airfoils.py EDITED 07-11: ellipses now get a trailing-edge gap (ELLIPSE_TE_GAP = 0.003, option --ellipse-te-gap, row R14). PROVISIONAL. NOT yet regenerated: the shapes on disk are still the old zero-gap ellipses.
First run_test.py result (old sweep): convergence per family NACA 74-90%, Joukowski 67-76%, G2Aero 43-57%, CST 37-50%, plate 18-31%, ellipse 0-5% of the 71 angles.
Diagnosis (single and sweep XFOIL runs, Re 2e5): (1) cold start at -5 deg lost cases -> fixed in xfoil_core.py; (2) zero-gap round ellipse tail -> XFOIL fails; a 0.2-0.5% gap fixes thick ellipses (19% and 25% give 35-71 angles at every Re) but the three gap values are statistically indistinguishable (medians 41/42/46 of 71); (3) very sharp noses (XFOIL max panel corner angle 70-88 deg for 0.5% plate, 2.2% CST; good airfoils 3.5-5, thin working ones 22-28) fail and more panels barely help (87.5 -> 73 deg at n=300). Thin ellipses 5-13% stay unreliable at any gap. UIUC TE gap: 67% sharp; median of the rest 0.30% (quartiles 0.20-0.50%).
UIUC results (data\xfoil_out, made with the OLD sweep) are NOT final: 665 of 6,660 (airfoil, Re) pairs empty, 29 airfoils with no data, 867 pairs missing the low end; a 28-pair sample of empty pairs re-run with the new sweep recovered at least one angle in 24 and 30+ angles in 15. Saved curves are not cut at stall (median curve ends 11.5 deg past CLmax). Old vs new recipe agree where flow is attached; they disagree 5.5-11.5 deg beyond CLmax and at about -4.5..-3.5 deg (cause of the latter unknown). Re-run only the empty/truncated UIUC pairs with the new sweep after the stall rule is applied.
Stall rule: user states it is CLmax + 2 deg. No record of this exists in the project files (handover only says "stall filter"); not yet coded. Confirm with user.
Open decisions / not built: nose screening (corner-angle cut-off, stage 3 in progress), stall rule in code, trailing-edge gap value from the real tunnel foil (needs measurement), NACA files are 100 pts/surface vs 200 for new families (XFOIL repanels to 160 anyway), full run of data\airfoils_gen, LSAT comparison, G2Aero/UIUC licence and Drela 1989 still "NOT YET READ" (see gen_new_airfoils.py docstring).
Order planned: nose screening -> apply cut-off in gen_new_airfoils.py -> regenerate + merge ONCE -> run_test.py (user runs in own terminal) -> stall rule -> full run (user runs in own terminal) + UIUC empty/truncated pairs -> LSAT comparison -> update this file.
User preferences: runs long jobs in own terminal; wants plain words (mechanical background), plan stated before any change, no unverified claims.
