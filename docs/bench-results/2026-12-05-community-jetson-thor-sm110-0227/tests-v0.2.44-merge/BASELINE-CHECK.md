# Why the terminal suite shows 17 failures on this merge

The 17 failing tests (`failing-tests.txt`) fail the same way on a **pristine `origin/main`
(v0.2.44, `464a7bde8`) worktree on this machine** - checked directly: the same 17-node set gives
16 failed / 1 passed in a batch and the remaining node fails standalone. They are version-constants,
screenshot and environment-dependent tests (app checkout, GPU lists), not related to any file this
merge touches. The Thor merge introduces no terminal test regression: on the v0.2.29 merge this same
suite was 5613 passed / 0 failed, and the delta here is exactly the upstream baseline delta.

Targeted suites on the merge (this machine): sm_110 test build 1084/1084 exit=0;
ctest targeted (nv_defaults_test, pool_cores_test, uma_mem_test, q36_expert_info_test,
q36_context_fit_test, prefill_fused_q36_test x2) 7/7 passed; fat engine build exit=0 with
`cuobjdump --list-elf`: 58 `sm_110` + 58 `sm_121` + 4 `sm_121a` cubins + compute_110 PTX.
