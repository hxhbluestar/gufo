# Per-runner prefill granularity and whole-batch greedy verification

`TextSchedulingProfile::prefill_unit_tokens` declares the positive scheduling
quantum for prompt work. It defaults to 512 tokens. The default granularity
constant now lives in the scheduling profile header.

`SpeculativeOptions::verify_whole_greedy_batch` lets a model that shares
projection work across rows verify a low-acceptance greedy batch without
forcing two-row chunks. The option defaults to false. Sampled verification
keeps the existing chunk policy. Rebuild consumers of both structures.
