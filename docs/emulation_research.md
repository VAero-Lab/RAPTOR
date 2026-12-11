# Emulation inputs: what was researched, what is synthetic

Product 5 needs inputs that neither RAPTOR nor Product 4 holds: separation minima, ground operation times, reliability, an order catalogue, surge shapes, weather over the day, background traffic and arbitrary drop points. This document records, for each one:

- what a web search found (retrieved **2026-12-09**);
- the sources;
- what is still synthetic.

The values themselves live in [`data/emulation_priors.json`](../data/emulation_priors.json). Every entry there is labelled:

| label | meaning |
|---|---|
| `researched` | taken from a cited source |
| `synthetic` | drawn from a stated distribution, with the seed recorded |
| `confirmed` | set by the project team; never overwritten |

`raptor_service/synthetic.py` draws the realizations and enforces the consistency rules. It never replaces a researched or confirmed value; when such a value breaks a rule, the synthetic side is adjusted, or the conflict is reported.

**Bottom line.** Very little of this is published for small medical drones. Only the following are researched:

- temperature limits for blood and vaccines;
- the 2-hour benchmark for lab-sample separation;
- the battery cycle-life class;
- a failure-rate range;
- the afternoon timing of Quito's convective rain;
- the existence of helicopter activity over Quito.

Separation minima, ground times, surge shapes and background traffic volumes are all **synthetic** and swept.

---

## 1. Separation minima between UAVs

**What was looked for.** Horizontal, vertical and time minima for small-UAS strategic deconfliction, from:

- DGAC Ecuador (RDAC 101);
- ICAO;
- EASA U-space;
- NASA/FAA UTM;
- the research literature.

**What was found.**

- **NASA UTM.** The UTM concept documents describe strategic deconfliction with 4D operation volumes and pre-departure delays as the resolution:
  - the Conflict Management Model;
  - TCL4 strategic deconfliction;
  - Tang et al., DASC 2022.

  None gives a single minimum for small UAS.
- **EASA U-space.** Regulation (EU) 2021/664 makes strategic conflict resolution a U-space service. The text found does not set numeric minima.
- **UAM.** One urban-air-mobility study uses manned-style separations of 1,200 ft horizontally and 500 ft vertically, far larger than small-drone practice.
- **Ecuador.** For Ecuador only the general drone rules were found (restrictions near aerodromes, heliports and state-security zones). There is no UTM separation provision.

**What is used.** Named synthetic defaults, swept in the validation:

| quantity | default | swept range |
|---|---|---|
| horizontal minimum | 100 m | 50–150 m |
| vertical minimum | 20 m | 15–30 m |
| time buffer | 60 s | 30–90 s |

The time buffer is the minimum time between two aircraft occupying the same tube cell, i.e. in-trail spacing.

The corridor band in which altitude changes are allowed, 60–150 m AGL, is researched from RAPTOR's own configuration: the cruise clearance floor and the relaxed ceiling.

**Sources.**

- [NASA UTM Conflict Management Model](https://ntrs.nasa.gov/api/citations/20205002076/downloads/UAS%20Traffic%20Management%20Conflict%20Management%20Model_v2.0.1.docx.pdf)
- [NASA TCL4 strategic deconfliction](https://humansystems.arc.nasa.gov/publications/Strategic_Deconfliction_Performance_TCL4.pdf)
- [Tang et al., DASC 2022](https://ntrs.nasa.gov/api/citations/20220009731/downloads/20220009731_Tang_DASC2022_manuscript_final.pdf)
- [UAM separation study](https://arxiv.org/pdf/2501.16599)
- [Regulation (EU) 2021/664](https://eur-lex.europa.eu/eli/reg_impl/2021/664/oj/eng)
- [Drones Across the World: Ecuador](https://eaglepubs.erau.edu/dronesacrosstheworld/chapter/ecuador/)

**Rules enforced.**

- The vertical minimum is smaller than the usable AGL band.
- The time buffer is at least the pad occupancy time.

## 2. Ground operation times

**What was found.** Operators publish few ground times.

- **Zipline** reduced the time from order to launch from about 10 minutes to about 1 minute.
- **Matternet's** landing station swaps the battery and inserts the package in under 60 s.
- **DJI** quotes about 25 s for the Dock 4 battery swap, and 90 s to 2 min for other systems.
- **Airrow** measured 2 minutes for an automated battery and payload swap, with 30 s as a target.

No source gives figures for a quadplane like the VA23, or for manual handling at a hospital.

**What is used.** Triangular priors (minimum, mode, maximum), all synthetic and informed by the figures above:

| operation | min | mode | max |
|---|---|---|---|
| preflight | 90 s | 180 s | 300 s |
| emergency preflight | 45 s | 60 s | 120 s |
| load | 45 s | 90 s | 180 s |
| unload | 45 s | 90 s | 180 s |
| pad occupancy | 30 s | 60 s | 90 s |
| battery swap | 25 s | 90 s | 180 s |
| charge rate | 0.5 C | 1 C | 2 C |

The charge rate is capped by the pack's `battery_max_c_rate` (10 C, from `data/vehicles/va23.json`).

The Product 4 defaults (180 / 60 / 90 / 90 / 60 / 180 s, 1 C) sit inside these ranges. The validation uses the Product 4 defaults for the cross-check and the drawn values (`ops_from_priors`) for the emulation scenarios.

**Sources.**

- [IEEE Spectrum on Zipline](https://spectrum.ieee.org/the-human-os/robotics/drones/ziplines-bigger-faster-drones-will-be-delivering-blood-in-the-united-states-this-year)
- [MIT Technology Review on Zipline](https://www.technologyreview.com/2018/04/03/144144/zipline-launches-the-worlds-fastest-commercial-delivery-drone/)
- [Matternet landing station](https://matternet.com/our-system-landing-station)
- [DroneDJ on DJI Dock 4](https://dronedj.com/2026/10/30/dji-dock-4-matrice-5td-drone/)
- [TechCrunch on Airrow](https://techcrunch.com/2022/06/23/airrow-is-automating-battery-and-payload-swapping-for-drones/)

**Rules enforced.**

- Swap time is shorter than the charge time.
- Emergency handling is no slower than routine handling.
- The charge rate is within the pack's C rating.

## 3. Aircraft and battery reliability

**What was found.**

- **Failure rates.** University of Minnesota reliability reports on small fixed-wing UAVs give 0.762–2.17 failures per 100 flight hours. A review quotes about 1 failure per 1,000 h for current drones. Risk models assume catastrophic rates of 10⁻⁵ to 10⁻⁶ per flight hour, which is a different quantity.
- **Cell cycle life.** 21700 cell datasheets rate cycle life at at least 80 % capacity after 500 cycles, at 0.5–1 C charge (Molicel P42A; Samsung 58E, which marks 1 C charge as "not for cycle life").

**What is used.**

| quantity | value | label |
|---|---|---|
| failure rate (as found) | 0.762–2.17 per 100 h | researched |
| failure rate (drawn) | uniform 0.1–2.17 per 100 h | synthetic |
| repair time | log-normal, median 4 h | synthetic (as in Product 4) |
| cycle life to 80 % | 500 cycles | researched, for the cell class; the VA23 cell's own datasheet is not in the repository |
| pack retirement threshold | state of health 80 % | synthetic (spec default) |

**Sources.**

- [UMN reliability report, part 1](https://users.cs.utah.edu/~tch/notes/refs/failure1.pdf)
- [UMN reliability report, part 2](https://users.cs.utah.edu/~tch/notes/refs/failure2.pdf)
- [PMC review](https://pmc.ncbi.nlm.nih.gov/articles/PMC6165073)
- [arXiv 2310.12349](https://arxiv.org/pdf/2310.12349)
- [Molicel P42A](https://www.18650batterystore.com/products/molicel-p42a?qv=Kj5iSnqku)
- [Samsung 58E](https://www.18650batterystore.com/products/samsung-58e-21700-battery)

**Rules.**

- A failed aircraft cannot be dispatched until repaired (simulator).
- Capacity fade and pack retirement are in the priors (`fade_per_cycle()`, `soh_retire`) but **not yet simulated**: every pack starts the day at full capacity. Over a one-day emulation this matters little (about 2–4 cycles per pack), but it is an open item in ROUND5.

## 4. Order contents and handling limits

**What was found.**

- **Red cells.** Stored at 2–6 °C and transported at 2–10 °C. ISBT, citing the Council of Europe, gives a maximum of 24 h in transit; the NSW Health Pathology policy agrees.
- **Platelets.** Kept at 20–24 °C (WHO cold-chain manual).
- **Vaccines.** Kept at 2–8 °C. A WHO short-range vaccine carrier must hold its cold life for at least 15 h at +43 °C.
- **Lab samples.** Serum or plasma should be separated from cells within 2 h of collection (Labcorp, and the 2024 LabMed stability study). Many analytes tolerate longer at room temperature. CLSI PRE04 governs, but its full text was not read.
- **Antivenom.** Liquid antivenoms depend on a cold chain (Segura et al. 2009); lyophilised ones tolerate room temperature. The storage section of the WHO antivenom guidelines (TRS 1004) was not read. The 2–8 °C used here is an **assumption**.

**What is used.** An eight-item catalogue:

- red cells;
- platelets;
- blood tubes;
- other samples;
- vaccines;
- antivenom;
- medication;
- emergency kit.

Each item carries a mass range (synthetic), a volume range (synthetic), a temperature range and a maximum transport time (researched where a source exists; see the per-field `origin`).

Cold-chain items get a **hard deadline**: the earlier of the urgency's response target and the item's maximum transport time. For blood, the regulatory 24 h limit is far looser than the clinical target, so the target governs.

**Sources.**

- [ISBT on red-cell transport](https://www.isbtweb.org/asset/3581CA97-1FF7-4C0B-85ACF61369E40C17)
- [NSW red-cell policy](https://pathology.health.nsw.gov.au/policies/red-blood-cell-storage-and-transport-policy)
- [WHO blood cold-chain manual](https://www.who.int/publications/i/item/92-4-154673-5)
- [WHO blood cold chain](https://www.who.int/teams/health-product-policy-and-standards/standards-and-specifications/blood-and-products-of-human-origin/blood-cold-chain)
- [WHO PQS vaccine carrier specification](https://extranet.who.int/prequal/sites/default/files/document_files/%5BWHO_PQS_E004_VC01.2%5D_Vaccine%20carrier%20PQS%20performance%20specification.pdf)
- [Labcorp specimen collection](https://www.labcorp.com/resource/introduction-to-specimen-collection)
- [LabMed 2024](https://www.degruyterbrill.com/document/doi/10.1515/labmed-2024-0062/html)
- [CLSI PRE04 sample](https://clsi.org/media/elfnnvht/pre04ed1e_sample.pdf)
- [Segura et al. 2009](https://core.ac.uk/download/489445788.pdf)
- [WHO TRS 1004 Annex 5](https://www.who.int/publications/m/item/snake-antivenom-immunoglobulins-annex-5-trs-no-1004)

**Rules (tested over generated orders).**

- Blood products come only from facilities with a blood bank.
- Lab samples go only to facilities with a clinical lab.
- Payload never exceeds the vehicle's 2.5 kg.
- Cold-chain items carry the hard deadline.

The service also refuses manual orders that break the first two rules when the facility attributes are known.

## 5. Demand surge shapes

**What was found.** No public hourly series of Quito ECU 911 calls, and no MSP epidemiological surge series, turned up in this pass.

**What is used.** Three synthetic templates:

- **Daily peak:** an hourly multiplier.
- **Outbreak:** a multi-day ramp over an area, with a higher emergency share.
- **Mass casualty:** blood and emergency kits within a radius of an incident point, with an emergency share of 0.6–0.9.

The validation's peak windows multiply every order type by ×2, ×3 or ×5 from 10:00 to 14:00. Blood and kits switch to an 80 % emergency split.

**Rules.**

- A surge raises the emergency share.
- A localised event decays with distance (Product 4 `Surge`).
- The order count in the window matches the multiplier. The validation reports the achieved ratio.

## 6. Weather over the emulated day

**What was found.** Studies of the equatorial Andean valley near Quito place the convective rain maximum at about 13:00–17:00 local time, with a secondary early-morning peak around 05:30–06:30 (an 80-station Andes–Amazon transect). No INAMHI hourly station series was retrieved.

**What is used.**

- **Wind.** A diurnal sinusoid around RAPTOR's own climatology:
  - `QUITO_ANNUAL_MEAN` 3.08 m/s at 10 m, gust factor 1.4 (researched, from `raptor/wind.py`);
  - amplitude 0.2–0.5 and peak hour 13–16 (synthetic);
  - log-normal gusts (synthetic).

  Grounding uses `raptor.wind.beaufort_limit_ms(5)`, conservative.
- **Rain.** A two-state hourly Markov chain whose wet-onset probability is highest in the researched peak hours. A wet hour is a no-fly window.

**Sources.**

- [Ruiz et al., EGU2020-20625](https://meetingorganizer.copernicus.org/EGU2020/EGU2020-20625.html)
- [Andes–Amazon transect](https://hal.sorbonne-universite.fr/hal-03429029v1/document)

**Rules.**

- Grounding uses the Beaufort limit.
- Flights already airborne finish their leg; the simulator holds only take-offs.

## 7. Background air traffic and temporary restrictions

**What was found.**

- **Helicopters.** Helicopters do fly medical and police missions over Quito:
  - the fire brigade's helicopter ambulance;
  - patient transfers through the ECU 911 helipad at Itchimbía;
  - police helicopter patrols over the north and centre in 2026.

  No flight counts were found.
- **Temporary restrictions.** No DGAC feed of temporary drone restrictions was found.

**What is used.** All synthetic:

- **Helicopter flights:** Poisson, 2–10 per day, between the Itchimbía helipad and hospitals, at 150–300 m AGL, with a reserved tube of ±300 m horizontally and ±60 m vertically.
- **Other drones:** 0–40 flights per day.
- **Temporary zones:** 0–2 per day, radius 0.5–2 km, lasting 1–4 h.

The helipad's existence is researched; its coordinates are approximate.

**Sources.**

- [MSP Ecuador, ECU 911 helipad and fire-brigade helicopter](https://www.salud.gob.ec/activacion-interinstitucional-permite-traslado-de-pacientes-pediatricos/)
- [Primicias, police helicopter patrols (2026)](https://primicias.ec/seguridad/helicoptero-policia-quito-detenidos-armas-droga-clausura-bares-132451/)

**Rules.**

- Background flights are reserved before any fleet leg and never moved (tested).
- An active temporary zone holds every leg that would cross it until it expires (tested).

## 8. Arbitrary delivery points

**What is used.** Population-weighted parish reference points (Product 4 demand zones), jittered by up to 1.5 km. Points are redrawn until they are inside the DEM and outside every prohibited airspace zone.

Snapping to OpenStreetMap open areas (parks, pitches, squares) is the intended next step, but no OSM extract is in the repository. Every arbitrary point is therefore treated as a **winch delivery**: no landing area, a 1-slot virtual pad, and the winch time added.

## 9. Visual assets

The live viewer is CesiumJS: it uses RAPTOR's DEM and OpenStreetMap imagery. Building footprints and heights are not loaded, and the building-clearance check of the spec is **not implemented**, because there are no building heights in the repository. RAPTOR plans on bare-earth terrain; this is stated in the viewer.

---

## Several realizations

`syn.realizations(20)` draws 20 seeded realizations. Validation scenario *r* uses order seed *r* and emulation-input draw *r*. `scripts/run_emulation_validation.py` reports KPIs across realizations and the share of realizations meeting each target.

The `synthetic` step of the validation checks every consistency rule over 1,000 draws; `tests/test_service_synthetic.py` repeats that check.
