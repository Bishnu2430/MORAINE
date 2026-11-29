# P2 Breach: plan

Weeks 8–12 of the plan (14 December 2026 – 17 January 2027); started early, on 29 November, after
P1 finished two weeks ahead.

- **Deliverable:** the Malpasset replay, the closed-basin rain test, and the 2023 Sikkim hindcast
  playing in the browser.
- **Gate:**
  - the Sikkim hindcast's errors are reported;
  - the solver settings are frozen;
  - the South Lhonak scenario set is baked.
- **Acceptance criteria this phase answers:**
  - AC-05: the solver passes the Ritter test and the Malpasset benchmark, with errors reported
    against the field data.
  - The Sikkim half of AC-06: the hindcast reports a timing error and a flooded-extent IoU.

## Decisions going in

- **Solver:** P0's Kurganov–Petrova scheme (`moraine/swe.py`), which passed 12 of 12 exact checks.
  P2 adds what a real flood needs: friction, water flowing in at a breach, water leaving the grid,
  rain, and a height datum for float32.
- **Clean water only.** The model does not carry sediment. Arrival time and flooded extent are
  claimed; depth is indicative. The 2023 flood carried a lot of debris, so this is a known limit,
  stated wherever the results appear.
- **Grid:** 30 m Copernicus GLO-30, the native spacing of the elevation data. Corridor from P0's
  terrain spike: 742 km², South Lhonak to Chungthang.
- **Settings are tuned on Sikkim only, then frozen** (AC-06). The Nepal events and Kedarnath (P3)
  run with them unchanged. The Sikkim scores are therefore a fit, not a test; P3 is the test.
- **Checks are fixed before each run.** Where a threshold depends on evidence not yet gathered
  (the Malpasset errors other models reach, how exactly the Sikkim timeline is known), the step
  first gathers that evidence and fixes the threshold, then runs.
- **Real runs go on a Colab GPU,** as the U-Net did. P0 measured the laptop at about 0.5 million
  cell-steps a second, which would take most of a day for one Sikkim run.

## Steps, each with its own check

1. **Solver physics for real floods. Done 29 Nov 2026, 9 of 9 checks passed** (`moraine/swe.py`,
   `scripts/p2_solver.py`; `solver-checks.csv`, chart `solver-step1.png`). Checked on the laptop
   against answers known exactly; no outside data.
   - **Results:**
     - Rain on the flat basin left 40 mm everywhere, off by 1.5 × 10⁻¹⁵ m. On the basin with
       hills, the water gained matched the 21,667 m³ that fell to 7 × 10⁻¹⁵.
     - The breach hydrograph's 30,000 m³ was all there, to rounding.
     - The dam break through the open end matched Ritter within 0.56% after 2.3% of the water had
       left. A wall in the same place gives 8.0%, as the wave reflects back.
     - Friction settled to 2.6265 m against Manning's 2.6265 m (0.002% off).
     - Every run's water was accounted for to 4 × 10⁻¹³ or better.
     - In float32 at 5,200 m the island lake moved at most 0.013 mm/s, against 17 mm/s before
       the datum.
     - P0's 12 checks all still pass.
   - **Info:**
     - In the friction channel the stored discharge reads 9.93 m²/s, 0.7% under the 10 poured in.
       Friction acts after each step's pull of gravity, so the stored value sits just under what
       each step carries; what is carried averages 10 and sets the right depth.
     - A still lake 3,700 m above the grid's lowest point moves at up to 9.7 mm/s in float32,
       where the datum cannot help. Step 2 compares float32 with float64 on the real valley.
     - Speed on the laptop, with friction, an inflow and an open side: 0.84 million cell-steps a
       second in float64 and 1.21 in float32, so the new physics costs little. A first timing read
       0.20, because it counted the set-up as well; the script now times the solver alone.
   - **What is added:**
     - Manning friction, applied semi-implicitly so it can slow water but never reverse it.
     - An inflow hydrograph: discharge over time poured into chosen cells, for the breach.
     - Open sides, where water leaves the grid, with the bed continued at its slope.
     - Rain: a rate over time, over the whole grid or as a field.
     - A height datum: elevations are held relative to the grid's lowest point.
   - **Bookkeeping:** every run counts the water poured in, rained, let out and added by the
     safety clamp, so its volume balance can be checked.
   - **Checks (gate):**
     1. **Rain on a closed basin:** rain falling on a flat, sealed basin raises the water by exactly
        the rain total, within 10⁻⁹ m. Over a basin with hills and islands, the water gained
        equals rain times area, within 10⁻¹⁰ of it.
     2. **Inflow keeps its volume:** a breach hydrograph poured into a sealed basin leaves exactly
        its own volume there, within 10⁻¹⁰ of it.
     3. **Water leaves cleanly:** a dam break in a channel whose downstream end is open matches
        Ritter's exact solution within 3% after the front has gone out. Volume in the channel plus
        volume let out equals the start, within 10⁻¹⁰.
     4. **Friction gives Manning's normal depth:** steady flow down a 1% slope at 10 m²/s with
        n = 0.05 settles to within 1% of the normal depth, 2.63 m.
     5. **float32 at altitude:** P0's still lake with islands, placed at 5,200 m, stays still to
        1 mm/s in float32. P0 measured 17 mm/s there before the datum.
     6. **Nothing from P0 breaks:** `scripts/p0_solver.py` still passes all its gate checks.
   - **Info only:**
     - the still lake 3,700 m above the grid's lowest point (South Lhonak above Chungthang),
       where the datum cannot help;
     - speed on the laptop.
2. **Speed and precision on a Colab GPU.** The step 1 checks and a grid the size of the Teesta
   corridor run on a T4 in float32 and float64. Thresholds are fixed before the run:
   - every step 1 check that passes on the laptop also passes on the GPU in float64;
   - a full Sikkim run is projected to take at most 30 minutes in the chosen precision. If it
     does not, run only the cells inside the valley corridor.
3. **Malpasset (AC-05).** The 1959 dam-break: the valley, the reservoir, and the field record of
   when three electricity transformers failed and how high the water marks reached.
   - First: download the benchmark data (with your approval) and collect the errors that
     published solvers reach on it.
   - The thresholds are fixed from those errors before our run.
4. **Sikkim inputs and evidence.** Fixed before any Sikkim run:
   - **Terrain and domain:** the P0 corridor, with the cells outside it shut off and the river's
     exit at Chungthang open.
   - **The breach:** the published range of released volume (about 50 million m³ in Sattar et
     al. 2025; Mohanty et al. 2026 differ) and of breach duration.
   - **The timeline:** when the breach began and when the flood reached Chungthang (about 00:30
     on 4 October), with how well each time is known.
   - **The flooded extent:** mapped from the first clear images after the flood.
   - **The thresholds for step 5,** set from how well that evidence is known.
5. **Sikkim hindcast, then freeze.** Tune Manning's n and the breach duration, within their
   published ranges, on the arrival time at Chungthang; report the flooded-extent IoU. Write the
   frozen settings with their checksum.
6. **South Lhonak scenario set.** Nine runs with the frozen settings (3 breach volumes × 3 breach
   durations), saved every 60 s of flood time.
   - Check: each run keeps its volume balance.
   - Check: each valley's files stay within the 20–25 MB budget, loaded one scenario at a time.
7. **The hindcast in the browser** (`web/`). The 2023 flood plays down the Teesta terrain and can
   be scrubbed through time.
   - Check: the first screen still loads in 6 MB or less.
   - Check: the frame-rate target holds on this laptop.
