# Facility attribute research

Retrieved 2026-12-09. Generated from `data/facility_research.json` by `scripts/write_facility_research_doc.py`; edit the JSON, not this file.

Values found in public sources for the DMQ facilities (ROUND5 §3.2). Each value has a source URL and retrieval date; disagreements are recorded in 'note'. Consumed by scripts/build_facilities_v2.py. Values not listed here were not found and stay null for the synthetic generator.

Order of precedence when the attribute table is built (`scripts/build_facilities_v2.py`):

1. **confirmed**: carried over from the paper's checked facility list;
2. **researched**: a public source, cited below;
3. **default**: the typology's default under MSP AM 00030-2020;
4. **synthetic**: drawn from `data/facility_priors.json` per realization. Synthetic values never replace the first two.

## Values found

| facility | attribute | value | source | note |
|---|---|---|---|---|
| H. Eugenio Espejo | typology | hospital_especialidades | [link](https://www.salud.gob.ec/hospital-de-especialidades-eugenio-espejo/) | MSP facility page; Primicias describes it as a third-level, highly specialised hospital. |
| H. Eugenio Espejo | beds | 426 | [link](https://www.primicias.ec/sociedad/personal-hospital-eugenio-espejo-quito-medicos-especialistas-134210/) | 426 beds per MSP as cited by Primicias. Disagreement: El Comercio reports an expansion to 502 censable beds (https://www.elcomercio.com/actualidad/ecuador/hospital-eugenio-espejo-amplia-su-capacidad-con-nuevas-camas-quito/); an older MSP page lists 416 inpatient beds. The MSP-cited figure is kept. |
| H. Carlos Andrade Marín (IESS) | typology | hospital_especialidades | [link](https://www.primicias.ec/sociedad/hospital-iess-carlos-andrade-marin-quito-medicos-especialistas-134705/) | Third-level, highly specialised hospital; IESS coverage documents list it as a high-complexity unit with national coverage. |
| H. Enrique Garcés | typology | hospital_general | [link](https://www.salud.gob.ec/hospital-general-enrique-garces-de-quito-cuenta-con-nuevas-areas-repotenciadas-en-el-area-de-laboratorio-clinico/) | MSP names it Hospital General Enrique Garcés. |
| H. Enrique Garcés | has_clinical_lab | True | [link](https://www.salud.gob.ec/hospital-general-enrique-garces-de-quito-cuenta-con-nuevas-areas-repotenciadas-en-el-area-de-laboratorio-clinico/) | Refurbished clinical laboratory (MSP, 2023). |
| H. Pablo Arturo Suárez | typology | hospital_general | [link](https://www.salud.gob.ec/hospital-general-pablo-arturo-suarez-hpas/) |  |
| H. Pablo Arturo Suárez | beds | 270 | [link](https://www.salud.gob.ec/hospital-general-pablo-arturo-suarez-hpas/) | MSP fact sheet: 270 beds endowed, 241 available. El Telégrafo (undated) reports 216. |
| H. Docente Calderón | typology | hospital_general | [link](https://www.salud.gob.ec/?p=34851) | MSP: Hospital General Docente de Calderón. |
| H. Docente Calderón | beds | 152 | [link](https://www.salud.gob.ec/?p=34851) | MSP profile: 152 endowed, 157 functioning; another MSP summary gives 156 inpatient beds. |
| H. Docente Calderón | has_emergency | True | [link](https://www.salud.gob.ec/el-hospital-general-docente-de-calderon-fortalece-el-triaje-deemergencias/) | Emergency department with triage (MSP). |
| H. San Bartolo | typology | hospital_especialidades | [link](https://dspace.ups.edu.ec/bitstream/123456789/7596/1/UPS-ST000570.pdf) | University thesis names it Hospital de Especialidades San Bartolo; lower trust than an MSP page, consistent with the legacy type. |
| H. de los Valles | beds | 79 | [link](https://repositorio.usfq.edu.ec/jspui/bitstream/23000/997/3/95141%20%28Tesis%29.pdf) | USFQ thesis (undated): 79 inpatient beds plus 9 ICU/neonatal ICU. May be out of date. |
| CS Guamaní (Tipo C) | typology | centro_salud_c | [link](https://www.salud.gob.ec/?p=34805) |  |
| CS Guamaní (Tipo C) | operating_hours | 24h | [link](https://www.salud.gob.ec/?p=34805) | MSP page: Monday to Sunday, 24 hours. A 2022 vaccination list shows 08:00-16:00, which is the vaccination schedule. |
| CS Chimbacalle | typology | centro_salud_c | [link](https://www.salud.gob.ec/chimbacalle/) | MSP: Centro de Salud Tipo C Chimbacalle. Hours conflict ("Monday to Friday, 24 hours" vs 08:00-17:00 in a 2022 MSP list) and are left to the generator. |
| CS Conocoto | typology | centro_salud_c | [link](https://www.salud.gob.ec/?p=14694) | Inferred: the MSP announces 24 h emergency and maternity services, which is the tipo C service profile; the page does not print the letter. |
| CS Conocoto | has_emergency | True | [link](https://www.salud.gob.ec/?p=14694) |  |
| CS Conocoto | operating_hours | 24h | [link](https://www.salud.gob.ec/?p=14694) |  |

## Parishes

MSP Coordinación Zonal 9 list of 87 health centres (2021): establishment, district and parish. No typology column. Confirms the centres below exist and where.
Source: <https://www.salud.gob.ec/wp-content/uploads/2021/09/CZ9-Listado-de-Centros-de-Salud-Coordinacion-Zonal-9-Salud-VACUNACION..pdf>

| facility | parish |
|---|---|
| CS Nº1 Centro Histórico | Centro Histórico |
| CS La Vicentina | Itchimbía |
| CS Chimbacalle | Chimbacalle |
| CS Lucha de los Pobres | La Argelia |
| SCS Magdalena | La Magdalena |
| SCS Quito Sur | La Magdalena |
| CS Chillogallo | Chillogallo |
| CS San Luis Chillogallo | Chillogallo |
| CS MSP Cotocollao | Cotocollao |
| CS Lloa | Lloa |
| CS Pintag | Píntag |
| SCS Pifo | Pifo |
| CS Tumbaco | Tumbaco |
| CS Guamaní (Tipo C) | Guamaní |
| CS Amaguaña | Amaguaña |
| CS Conocoto | Conocoto |
| CS Guangopolo | Guangopolo |
| CS Nanegalito | Pacto |

## Notes

- **cs-nanegalito**: The legacy catalogue lists 'H. Nanegalito' as Hospital Básico; the MSP Zone 9 list has the establishment as 'C.S PACTO /NANEGALITO', a health centre. The paper's corrected coordinates (CS Nanegalito) are used and the hospital entry merged into it. Letter (A/B/C) not found: named default tipo A.
- **helipads**: No public source found confirming a helipad at any of the facilities. Searches found the ECU 911 helipad at Itchimbía and the El Inga helibase, neither a facility here. Landing areas are therefore all synthetic.
- **unresolved**: Bed counts and levels for HE-1 (military), Hospital Quito N.1 (police), IESS Quito Sur, SOLCA Quito, Metropolitano, Vozandes and the other private hospitals were not found in a pinned public source; the search returned partial figures without a document that could be cited (see docs/facility_research.md).

## Provenance of every attribute (base file, before synthetic filling)

| attribute | confirmed | default | missing | researched | synthetic |
|---|---|---|---|---|---|
| typology | 0 % | 80 % | 0 % | 20 % | 0 % |
| care_level | 0 % | 80 % | 0 % | 20 % | 0 % |
| operating_hours | 0 % | 0 % | 96 % | 4 % | 0 % |
| beds | 0 % | 0 % | 91 % | 9 % | 0 % |
| has_pharmacy | 0 % | 0 % | 100 % | 0 % | 0 % |
| has_clinical_lab | 0 % | 0 % | 98 % | 2 % | 0 % |
| has_blood_bank | 0 % | 0 % | 100 % | 0 % | 0 % |
| has_emergency | 0 % | 0 % | 96 % | 4 % | 0 % |
| landing_area | 0 % | 0 % | 100 % | 0 % | 0 % |
| landing_area_m2 | 0 % | 0 % | 100 % | 0 % | 0 % |
| n_pads | 0 % | 0 % | 100 % | 0 % | 0 % |
| can_host_base | 0 % | 0 % | 100 % | 0 % | 0 % |
