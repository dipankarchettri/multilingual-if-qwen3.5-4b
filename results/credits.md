| date | call | dataset | credits |
|---|---|---|---|
| 2026-12-05 | localize es-MX 5 rows (live test) | b918522d | 1 |
| 2026-12-05 | invent 100 English seed prompts (pilot) | e0c1fb47-26b1-4d43-b331-5db424fb4214 | 10 |
| 2026-12-05 | adapt: English completions for 100 composed prompts (pilot) | 289c73ed | 1 |
| 2026-12-05 | localize sw-KE + yo-NG, 98 rows each (pilot) | c4ec1396 | 2 |
| 2026-12-05 | translate sw + yo, 98 rows each (pilot) | ca9ecac3 | 2 |
| 2026-12-05 | invent 300 English seed prompts (main) | 7c4fb523-59d5-4384-af5d-1ad5afd9304f | 30 |
| 2026-12-05 | adapt: English completions for 300 composed prompts (main) | 0951adbd-d438-4fca-95ec-8488823a8803 | 3 |
| 2026-12-05 | localize 379 rows x 12 langs (main) | bfbed0be-17f6-426a-bbcc-2fa2bdf6afb6 | 46 |
| 2026-12-05 | translate 379 rows x 12 langs (main) | 2d89568e-f250-4ba3-b09a-ddbe5e4f297d | 46 |
| 2026-12-05 | AutoScientist run A localize (lr 1e-4, batch 8, 21 steps) | c61f44f2 | 0 (balance unchanged at 1,109) |
| 2026-12-06 | AutoScientist run B translate v1 (21 steps) | 431ee852 | 0 |
| 2026-12-06 | AutoScientist runs localize v2 + translate v2 (3 epochs, 63 steps each) | 93264bab, 358891cd | 0 |
| 2026-12-14 | AutoScientist alignment v7 (DPO from v6, 19,953 pairs) | see results/train-dpo-v7-create.json | 0 (training has not been charged) |
| 2026-12-14 | adapt: 3,640 English intake messages | 04754ea7-5ca9-43ec-b9ea-61dcefdc3709 | 37 (estimate) |
| 2026-12-14 | translate intake messages yo/sw/kk/bn, first pass | 8a1e899f, e80e8f8c, e1751199, ed8f4195 | 33 (estimate) |
| 2026-12-14 | translate intake retries (rows returned without translation), 2 passes x 4 languages | 42212d4a, 1213698a, a6c29718, 39cd9c15, 3f295b84, 8d97c7ff, c88f8d23, 662b1056 | 45 (estimate) |
| 2026-12-14 | AutoScientist SFT intake-v1 (warm start from v7) | bd94fb69-ed4b-4aa0-a68a-ff0fe95b3128 | 0 |
