Query for Datasets in Construction of Concept Graph

TITLE-ABS-KEY searches title + abstract + keywords + index terms — the right scope for parameter mentions.
pharmacokinetic* wildcard catches "pharmacokinetics", "pharmacokinetic", "pharmacokinetically".
Short tokens ka/vd/cl are dangerous in Scopus (they match inside other words). Two options to harden:
(a) Keep them as above but rely on the AND pharmacokinetic* context to suppress noise — fine for a first sweep.
(b) Replace each short symbol with a proximity pair: "ka" W/5 "absorption", "vd" W/5 "distribution", "cl" W/5 "clearance". Recommended for the final curated pass.
PUBYEAR < 2022 enforces the pre-2022 rule at the year level. For the December 2021 hard cutoff, the interface date-range filter should also be set to 01 Jan 1900 – 31 Dec 2021 (Scopus → Refine results → Year → custom range), because PUBYEAR alone cannot split Dec 2021 from earlier-2022 publications with back-dated e-publication.
LIMIT-TO(DOCTYPE,"ar") + "cp" keeps original research articles and conference papers. Scopus does not have a dedicated "clinical trial" doctype, so screening for primary clinical-trial reports is deferred to the QtNER/citation-anchoring step on the retrieved set.
EXCLUDE lines drop reviews (re), editorials (ed), chapters (ch), books (bk), conference reviews (cr), notes (no), letters (le), short surveys (sh), and abstract reports (ab) — the secondary/derivative sources most likely to carry laundered values.
Retracted items: Scopus has no clean retracted flag in the query string. After export, records whose Coverage/Source title carries a retraction notice should be filtered out, or cross-checked against the Retraction Watch database by DOI.
LIMIT-TO(LANGUAGE,"English") restricts the corpus to English-language literature; removal is appropriate if non-English primary studies are to be included.
