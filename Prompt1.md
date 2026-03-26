You are editing a Python project that will implement the paper on Least-Action Movement Integrated Gradients. For this task, do **not** implement the mathematical logic yet. Only create the project skeleton, canonical interfaces, type definitions, config schemas, constants, CLI stubs, and test stubs.

## Primary goal

Create a clean, function-based project scaffold for a PyTorch implementation of the paper, with strict canonical naming and no ambiguous API choices left open.

## Hard scope boundaries

You must do all of the following:

* create the directory structure and files exactly as specified below
* add `dataclass` config schemas
* add `TypedDict` result schemas
* add canonical-name constants in a dedicated Python module
* add function stubs with complete signatures, docstrings, and type hints
* add minimal `pytest` test stubs for import/interface/smoke behavior
* add CLI stubs for running a single method and an experiment suite
* use `raise NotImplementedError` in algorithmic stubs

You must **not** do any of the following:

* do not implement the mathematical algorithms yet
* do not invent heuristics for IDGI, guided IG, measure optimization, or joint optimization
* do not change the required project layout
* do not introduce class hierarchies, registries, or abstract base classes
* do not parse Markdown files at runtime
* do not rename canonical variables or create alternative output schemas
* do not add support for Synthetic experiment 8.1
* do not add VGG or ViT support yet
* do not add extra files beyond the ones requested unless required for imports such as `__init__.py`

## External spec files you must respect

There is an existing Markdown notation spec intended for humans and agents. Treat it as the naming source of truth, but do **not** parse it at runtime.

Instead, create a Python constants module:

* `least_action_ig/canonical_names.py`

and place canonical names and schema key constants there so the rest of the codebase imports from Python, not from Markdown.

## Required project layout

Create exactly this structure:

```text
least_action_ig/
  __init__.py
  canonical_names.py
  config.py
  types.py

  models/
    __init__.py
    score.py
    resnet.py

  paths/
    __init__.py
    straight.py
    velocity.py

  metrics/
    __init__.py
    step_metrics.py
    quality.py
    completeness.py

  optim/
    __init__.py
    measure.py
    path.py
    alternating.py

  methods/
    __init__.py
    ig.py
    idgi.py
    guided_ig.py
    measure_opt.py
    joint_opt.py

  experiments/
    __init__.py
    configs.py
    runner.py
    reporting.py

  utils/
    __init__.py
    tensor_ops.py
    numerical.py

scripts/
  run_method.py
  run_experiment.py

tests/
  test_shapes.py
  test_interfaces.py
  test_smoke.py
```

## Architectural rules

Use a strictly function-based architecture.

Allowed:

* `dataclass`
* `TypedDict`
* module-level functions
* module-level constants

Forbidden:

* abstract base classes
* service locators
* plugin registries
* factory hierarchies
* method runner classes
* class-based algorithm implementations

## Config and output typing rules

Use:

* `dataclass` for all configuration objects
* `TypedDict` for all result/output payloads

Do not use dataclasses for the main attribution result payload.

## Canonical naming rules

Use these canonical names exactly in executable code where applicable:

* `input_tensor`
* `baseline_tensor`
* `input_delta`
* `t_grid`
* `path_points`
* `path_deltas`
* `step_scores`
* `step_grads`
* `pred_delta_f`
* `actual_delta_f`
* `lin_residual`
* `step_fidelity`
* `step_weights`
* `effective_weights`
* `phi_mean`
* `phi_var`
* `phi_cv2`
* `quality_score`
* `measure_logits`
* `velocity_logits`
* `velocity_matrix`
* `step_contribs`
* `attributions`

### Forbidden alternative names in executable code

Do not introduce any of these names in executable code as competing aliases:

* `step_delta`
* `x_k`
* `x_baseline`
* `mu`
* `nu`
* `phi`
* `weights`
* `scores`
* `path`
* `df`
* `dk`
* `deltaf`
* `var_phi`
* `cv2_phi`

### Local alias policy

Local aliases are allowed only for indexed single-step views derived from canonical collections, such as:

* `path_point_k = path_points[k]`
* `path_delta_k = path_deltas[k]`

Do not use short mathematical aliases like `mu`, `nu`, `phi`, `d`, `df`, `r`, `path`, `weights`, or `scores` even locally.

## Canonical names module requirements

In `least_action_ig/canonical_names.py`, define:

* `METHOD_NAMES`
* `BASELINE_MODES`
* `ATTRIBUTION_RESULT_KEYS`

Use tuples of strings, not enums.

Expected method names:

* `"ig"`
* `"idgi"`
* `"guided_ig"`
* `"measure_opt"`
* `"joint_opt"`

Expected baseline modes:

* `"zero"`

Expected attribution result keys:

* `"attributions"`
* `"path_points"`
* `"path_deltas"`
* `"step_scores"`
* `"step_grads"`
* `"pred_delta_f"`
* `"actual_delta_f"`
* `"lin_residual"`
* `"step_fidelity"`
* `"step_weights"`
* `"effective_weights"`
* `"phi_mean"`
* `"phi_var"`
* `"phi_cv2"`
* `"quality_score"`
* `"completeness_error"`

Also add small helper validation functions if useful, but keep them simple and dependency-free.

## Type definitions

In `least_action_ig/types.py`, define:

* `MethodName = Literal["ig", "idgi", "guided_ig", "measure_opt", "joint_opt"]`
* `BaselineMode = Literal["zero"]`

Define a `TypedDict` named `AttributionResult` with exactly these keys:

* `attributions`
* `path_points`
* `path_deltas`
* `step_scores`
* `step_grads`
* `pred_delta_f`
* `actual_delta_f`
* `lin_residual`
* `step_fidelity`
* `step_weights`
* `effective_weights`
* `phi_mean`
* `phi_var`
* `phi_cv2`
* `quality_score`
* `completeness_error`

Values should be typed broadly enough for PyTorch tensors, for example using `torch.Tensor`.

Do not add extra required keys such as `method_name`, `runtime_sec`, or `target_index` to `AttributionResult`.

## Config schema requirements

In `least_action_ig/config.py`, create these dataclasses:

* `ModelConfig`
* `PathConfig`
* `MeasureOptConfig`
* `PathOptConfig`
* `MethodConfig`
* `ExperimentConfig`

Use explicit typed fields and defaults where appropriate.

### Required fields

`ModelConfig`

* `model_name: str = "resnet50"`
* `pretrained: bool = True`

`PathConfig`

* `num_steps: int = 64`
* `baseline_mode: BaselineMode = "zero"`

`MeasureOptConfig`

* `num_measure_iters: int = 0`
* `entropy_reg: float = 0.0`
* `measure_lr: float = 1e-2`

`PathOptConfig`

* `num_path_iters: int = 0`
* `num_groups: int = 1`
* `path_lr: float = 1e-2`

`MethodConfig`

* `method_name: MethodName = "ig"`
* `target_index: int = 0`

`ExperimentConfig`

* `seed: int = 0`
* `device: str = "cpu"`
* plus nested fields for:

  * `model: ModelConfig`
  * `path: PathConfig`
  * `measure_opt: MeasureOptConfig`
  * `path_opt: PathOptConfig`
  * `method: MethodConfig`

Use `field(default_factory=...)` for nested dataclasses.

## Experiments config module

In `least_action_ig/experiments/configs.py`, add thin helpers around `ExperimentConfig`, such as:

* `build_default_experiment_config() -> ExperimentConfig`

Do not duplicate dataclass definitions there.

## Model modules

### `least_action_ig/models/score.py`

Create:

* `compute_target_score(model: torch.nn.Module, input_tensor: torch.Tensor, target_index: int) -> torch.Tensor`

Behavior for now:

* only docstring and signature
* describe that target score is the raw logit for the target class
* body should raise `NotImplementedError`

### `least_action_ig/models/resnet.py`

Create:

* `build_resnet50_model(pretrained: bool = True) -> torch.nn.Module`

Behavior for now:

* minimal import-safe stub
* docstring must say this is the only supported backbone in the initial scaffold
* body should raise `NotImplementedError`

## Path modules

### `least_action_ig/paths/straight.py`

Create:

* `build_straight_path(input_tensor: torch.Tensor, baseline_tensor: torch.Tensor, num_steps: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]`

Return order must be exactly:

* `t_grid`
* `path_points`
* `path_deltas`

Body: `raise NotImplementedError`

### `least_action_ig/paths/velocity.py`

Create:

* `build_velocity_path(input_tensor: torch.Tensor, baseline_tensor: torch.Tensor, velocity_matrix: torch.Tensor, feature_to_group: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]`

Return order must be exactly:

* `path_points`
* `path_deltas`

Body: `raise NotImplementedError`

## Metrics modules

### `least_action_ig/metrics/step_metrics.py`

Create:

* `compute_step_metrics(step_scores: torch.Tensor, step_grads: torch.Tensor, path_deltas: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]`

Return order must be exactly:

* `pred_delta_f`
* `actual_delta_f`
* `lin_residual`
* `step_fidelity`

Body: `raise NotImplementedError`

### `least_action_ig/metrics/quality.py`

Create:

* `compute_effective_weights(step_weights: torch.Tensor, actual_delta_f: torch.Tensor, eps: float) -> torch.Tensor`
* `compute_quality_metrics(effective_weights: torch.Tensor, step_fidelity: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]`

Return order for `compute_quality_metrics` must be exactly:

* `phi_mean`
* `phi_var`
* `phi_cv2`

Body: `raise NotImplementedError`

Docstrings must state:

* `phi_var` corresponds to `Var_nu(phi)`
* `phi_cv2` corresponds to `CV^2(phi)`

### `least_action_ig/metrics/completeness.py`

Create:

* `compute_attributions(step_weights: torch.Tensor, step_grads: torch.Tensor, path_deltas: torch.Tensor) -> torch.Tensor`
* `rescale_for_completeness(attributions: torch.Tensor, input_score_delta: torch.Tensor, eps: float) -> torch.Tensor`
* `compute_completeness_error(attributions: torch.Tensor, input_score_delta: torch.Tensor) -> torch.Tensor`

Bodies: `raise NotImplementedError`

## Optimization modules

### `least_action_ig/optim/measure.py`

Create:

* `optimize_measure(...)`

Use an explicit signature, not `*args` or `**kwargs`. Include at least:

* `step_scores`
* `step_grads`
* `path_deltas`
* `measure_opt_config`
* `eps`

Return type should be documented clearly, ideally returning `step_weights`.

Body: `raise NotImplementedError`

### `least_action_ig/optim/path.py`

Create:

* `optimize_path(...)`

Use an explicit signature, not `*args` or `**kwargs`. Include at least:

* `input_tensor`
* `baseline_tensor`
* `step_weights`
* `path_opt_config`
* `eps`

Return type should be documented clearly, ideally returning:

* `velocity_matrix`
* `path_points`
* `path_deltas`

Body: `raise NotImplementedError`

### `least_action_ig/optim/alternating.py`

Create:

* `alternating_optimization(...)`

Use an explicit signature, not `*args` or `**kwargs`. Include at least:

* `input_tensor`
* `baseline_tensor`
* `experiment_config`
* `eps`

Return type should be documented clearly.

Body: `raise NotImplementedError`

## Method modules

Each method module must expose exactly one top-level runner:

* `least_action_ig/methods/ig.py` -> `run_ig`
* `least_action_ig/methods/idgi.py` -> `run_idgi`
* `least_action_ig/methods/guided_ig.py` -> `run_guided_ig`
* `least_action_ig/methods/measure_opt.py` -> `run_measure_opt`
* `least_action_ig/methods/joint_opt.py` -> `run_joint_opt`

Each function must:

* use explicit signatures
* accept at least:

  * `model`
  * `input_tensor`
  * `experiment_config`
  * `eps`
* return `AttributionResult`
* contain a clear docstring describing the method role
* body should raise `NotImplementedError`

Do not implement any method logic yet.

## Experiment modules

### `least_action_ig/experiments/runner.py`

Create:

* `run_single_method(model: torch.nn.Module, input_tensor: torch.Tensor, experiment_config: ExperimentConfig, eps: float) -> AttributionResult`
* `run_experiment_suite(model: torch.nn.Module, input_tensors: torch.Tensor, experiment_config: ExperimentConfig, eps: float) -> list[AttributionResult]`

Bodies: `raise NotImplementedError`

### `least_action_ig/experiments/reporting.py`

Create import-safe stubs for reporting helpers, such as:

* `summarize_results(results: list[AttributionResult]) -> dict[str, float]`
* `format_results_table(results: list[AttributionResult]) -> str`

Bodies: `raise NotImplementedError`

## Utility modules

### `least_action_ig/utils/numerical.py`

Create:

* `DEFAULT_EPS: float = 1e-8`

Optionally add small helpers such as:

* `safe_divide(...)`
  but keep them as stubs if added.

### `least_action_ig/utils/tensor_ops.py`

Create import-safe placeholder helpers only if needed, with stubs and docstrings.

## Package `__init__.py` files

Every package should have an `__init__.py` that only exports minimal public symbols and does not perform heavy imports or model construction.

## CLI scripts

### `scripts/run_method.py`

Create a CLI stub that:

* uses `argparse`
* accepts at least:

  * `--method-name`
  * `--target-index`
  * `--device`
  * `--num-steps`
* builds a default `ExperimentConfig`
* validates the method name against canonical constants
* does not actually run algorithms yet
* ends with `raise NotImplementedError` after parsing/config assembly

### `scripts/run_experiment.py`

Create a CLI stub that:

* uses `argparse`
* accepts at least:

  * `--device`
  * `--num-steps`
  * `--seed`
* builds a default `ExperimentConfig`
* does not actually run experiments yet
* ends with `raise NotImplementedError` after parsing/config assembly

## Tests

Use `pytest`.

Create the following tests:

### `tests/test_interfaces.py`

Must verify:

* modules import successfully
* required top-level functions exist with exact names
* required config classes exist
* required constants exist

### `tests/test_shapes.py`

For now, only add placeholder tests or interface-level assertions that do not require algorithm implementations. They may instantiate configs and inspect types.

### `tests/test_smoke.py`

Must verify that calling selected stubs raises `NotImplementedError`, for example:

* `build_straight_path(...)`
* `compute_step_metrics(...)`

Do not write mathematical correctness tests yet.

## Documentation quality

Every public function and dataclass must have:

* a concise docstring
* parameter descriptions where helpful
* a note when the function is intentionally a scaffold stub

## Import and dependency rules

* use Python 3.10+ style type hints
* use PyTorch types where appropriate
* avoid optional third-party dependencies beyond PyTorch and pytest
* keep the scaffold import-safe
* do not instantiate a pretrained model at import time

## Style rules

* keep code simple and explicit
* no hidden magic
* no metaprogramming
* no dynamic attribute injection
* no silent defaults outside dataclass defaults
* no wildcard imports

## Final deliverable expectations

At the end of this edit, the repository should contain:

* the exact scaffolded layout above
* canonical names centralized in `canonical_names.py`
* configs as dataclasses
* result typing as `TypedDict`
* all required function stubs with exact names/signatures
* import-safe code
* minimal `pytest` tests for interface and smoke behavior

Do not leave TODO placeholders without signatures. Every required function must already exist as a stub with explicit typed parameters and typed returns.
