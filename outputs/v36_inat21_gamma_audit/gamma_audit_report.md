# iNaturalist21 gamma audit

## Answers

- mpf300 order: gamma=5 `0.696`; best diagnostic gamma=20 `0.736`.
- mpf300 class: gamma=5 `0.715`; best diagnostic gamma=2 `0.743`.
- mpf300 phylum: gamma=5 `0.745`; best diagnostic gamma=1 `0.779`.
- mpf300 kingdom: gamma=5 `0.573`; best diagnostic gamma=1 `0.622`.
- Per-regime semantic best gamma is diagnostic only and must not replace the long-tail audit.
- The predeclared flat-cache selection chooses the sharpest tested gamma in every completed regime; this improves flat classification but can mask source-starvation collapse at some taxonomy levels.
- random315k: zero source rows fall from `91.84%` at gamma=5 to `13.42%` at gamma=20.
- random315k: gamma=20 order/class/phylum/kingdom NMI = `0.744`/`0.691`/`0.000`/`0.000`.
- full: zero source rows fall from `91.02%` at gamma=5 to `7.25%` at gamma=20.
- full: gamma=20 order/class/phylum/kingdom NMI = `0.765`/`0.758`/`0.742`/`0.000`.
- The blanket claim that random315k/full collapse across reasonable gamma is not supported: gamma=15-20 recovers order/class, and full gamma=20 also recovers phylum. Kingdom remains collapsed, and random315k phylum remains collapsed.
- Recommendation: keep gamma=5 only as the fixed historical operating point in the main long-tail audit, and add the fixed-grid robustness table to the appendix with the scale-dependence stated explicitly.
- Do not update the five-seed mpf300 Table-8 DCH row from this seed-0 audit. If the paper adopts the flat-selected gamma=20 policy, first run all five mpf300 seeds at gamma=20.
