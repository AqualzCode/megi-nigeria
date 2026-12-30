# MEGI Nigeria pilot

Estimates of gaps in menstrual health resources for Nigeria's 774 local government areas (LGAs), from the 2024 national survey and satellite data. Built by Adrastea, a student-led research team working toward nonprofit status.

**Status: first version for feedback. Not yet a basis for allocating supplies.**

Open `docs/index.html` for the map. Run `./run_all.sh` to rebuild everything. No accounts or keys are needed.

## What we found
- Regional differences in Nigeria are large and real: 8% to 90% of women use a pad, tampon or cup, depending on the state.
- With a whole zone hidden, satellite data predicts the product gap about as well as a household wealth survey (R² 0.63 for both). It does **not** clearly add information beyond wealth.
- For toilets, satellite data does better than the wealth survey (average miss 2.5 points smaller, 95% interval 0.1 to 4.9).
- Products and toilets passed our test for adding local detail. Privacy and handwashing did not, so they stay at state level.
- About 17 to 20 million women aged 15-49 go without a pad, tampon or cup. Supplying them would cost roughly ₦74-88 billion a year with reusable sets (90% range ₦58-239 billion) or ₦424-505 billion with disposables (₦332-842 billion). These rest on weak price data.
- With supplies for 10% of women, choosing states by zone survey plus satellite data would put 81% of supplies with women who lack products, against 68% using zone results alone and 37% spread evenly. The satellite gain over zone results is 12 points (95% interval -0.1 to 22, so just short of conclusive) and about the same as a wealth survey gives (82%).

## Steps
| Script | What it does |
|---|---|
| `00_pick_pilot` | Scores every DHS survey that asks about menstrual hygiene |
| `01_fetch` | Downloads survey results and open geodata |
| `02_satellite` | Puts Sentinel-2, land cover, nightlights, water and population on a 1 km grid |
| `03_osm` | Distances to roads, pharmacies, clinics, schools and markets |
| `04_table` | One row per state (training) and per LGA (prediction) |
| `05_model` | Seven models, tested by hiding one zone at a time |
| `06_estimate` | LGA estimates and 90% ranges, adjusted to match state survey results |
| `check_stability` | Repeats the test with 8 random seeds and with each state left out |
| `08_finance` | Cost of closing the product gap, and a test of budget targeting. Runs before `07_map_data` |
| `07_map_data` | Packs the results for the map |

## Rule for showing LGA detail
A layer gets LGA detail only if, knowing just the zone average, the model predicts differences between states with R² of at least 0.2 and at least 95% bootstrap probability of beating "every state equals its zone". The rule was set after seeing the first results, so treat it as a sensible filter, not a pre-registered test.

## Data dictionary: `data/open/megi_nigeria_lga_estimates.csv` (also `.geojson`)
| Column | Meaning |
|---|---|
| `product_gap` | % of women 15-49 who used no pad (disposable or reusable), tampon or cup in their last period |
| `privacy_gap` | % of women with no private place to wash and change |
| `toilet_gap` | % of people without a basic toilet (improved, not shared) |
| `handwash_gap` | % of people without a handwashing place with soap and water |
| `*_low`, `*_high` | 90% range |
| `*_detail` | `lga_model` = modelled for the LGA; `state_survey` = the state's survey result |
| `combined_score` | Plain average of the four gaps |
| `unusual_share`, `confidence` | Share of inputs outside what the 37 states cover, and the flag based on it |

## Finance files
- `pipeline/finance_assumptions.json`: every price and delivery assumption, with its source and how strong it is. Edit this and rerun `08_finance` and `07_map_data`.
- `data/open/finance_lga.csv`: women who menstruate, women without products, remoteness (0 to 1) and cost to close the gap for each LGA. `reusable` costs are spread over the set's life; all costs are in naira.
- `data/open/finance_summary.json`: national totals. Low and high ends come from 5,000 random draws over the assumptions.
- `data/open/targeting_test.csv`: share of supplies reaching women without products, for five ways of choosing states and five budgets. `gain_vs_zone`, `lo` and `hi` are fractions with a 95% bootstrap interval over states.

Two population sources disagree: WorldPop places fewer women in the north than the survey's own weights do. That is why totals are given as a pair.

## Known limits
- Prices come mostly from one vendor's web pages. Delivery and remoteness costs are our own guesses. Get real quotes before using any total.
- The targeting test chooses between states. Choosing LGAs within a state is untested. It assumes supplies go to women at random within an area and that all are used.
- Trained on 37 state averages. Local detail was tested from zone to state, never against real LGA data. Ranges are probably too narrow for LGAs.
- Most women counted in `product_gap` use cloth, which the survey treats as an appropriate material. This is a gap in product reach, not a judgement.
- Toilets and handwashing are household measures, not school or clinic measures. No public regional data was found for disposal, first-period age, missed activities or knowledge.
- Sentinel-2 and land cover are from 2021; the survey is from December 2023 to May 2024. OpenStreetMap is incomplete in rural areas.
- Planned layers not used yet: GHSL (server offline until January 4, 2027), Google/Microsoft building footprints, Landsat.

## Next step that matters most
Replace the 37 state averages with about 1,400 survey clusters. That needs a DHS Program account, a project description and a separate GPS data request at dhsprogram.com. Then buffer clusters by 2 km (urban) and 5 to 10 km (rural), because DHS shifts their positions for privacy.

## Licences and credit
Proposed, for the team to confirm: code MIT, estimates CC BY 4.0. Inputs keep their own terms: OpenStreetMap (ODbL, share-alike on derived databases, so check this before final release), ESA WorldCover (CC BY 4.0), WorldPop (CC BY 4.0), geoBoundaries (CC BY 4.0), JRC Global Surface Water, VIIRS nightlights from the Earth Observation Group via Zenodo record 17294744, and The DHS Program API.
