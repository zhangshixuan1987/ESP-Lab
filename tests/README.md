# Test organization

Test modules are named for the scientific or workflow behavior they protect,
not for when or why they were added. Prefer names such as
`test_data_access_obs.py` and `test_modes_of_variability_teleconnections.py`.

There is one module per code area, e.g. `test_data_access_e3sm.py`,
`test_leadtime_workflow.py` (atmosphere and ocean 1a notebooks),
`test_regional_skill.py` (2a), `test_modes_of_variability_*.py` (5a/5b),
`test_initial_shock*.py` (6a/6b). Add new tests to the module of the code they
test instead of creating a new file; within a module, a commented banner groups
related tests.

Maintenance rules:

- keep one authoritative module for each behavior domain;
- do not add numbered, `new`, `orig`, or implementation-experiment suffixes;
- test production functions rather than copying their logic into a test;
- use deterministic synthetic data and explicit expected coordinates or values;
- express scientific invariants, such as conservation, equivalent longitude
  conventions, valid probability bounds, or preservation of a uniform field;
- skip unavailable optional runtimes explicitly, without weakening assertions
  when the runtime is available;
- place notebook architecture and resource-lifecycle checks in descriptively
  named notebook test modules.
