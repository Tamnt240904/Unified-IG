You are continuing a Python project scaffold for a PyTorch implementation of the Least-Action Movement Integrated Gradients paper.

This task is **not** to implement full attribution methods yet. Your scope is limited to implementing only the first three mathematical primitives:

* `compute_target_score`
* `build_straight_path`
* `compute_step_metrics`

You must also add focused tests for these primitives.

## Scope of allowed edits

You may edit only these files:

```text
least_action_ig/models/score.py
least_action_ig/paths/straight.py
least_action_ig/metrics/step_metrics.py
least_action_ig/utils/numerical.py
tests/test_shapes.py
tests/test_smoke.py
tests/test_interfaces.py
```

If an import line in one of those files needs to be adjusted, do so. Do not edit any other files.

## Hard boundaries

You must do all of the following:

* implement `compute_target_score`
* implement `build_straight_path`
* implement `compute_step_metrics`
* keep all canonical names unchanged
* keep all function names unchanged
* keep all return orders unchanged
* add validation with clear `ValueError` messages where specified
* add focused `pytest` tests for the implemented behavior
* use CPU-based tests with `torch.float32`
* use `torch.allclose` for floating-point comparison tests

You must not do any of the following:

* do not change any public function name
* do not change any return order
* do not change the output schema defined earlier
* do not implement `quality.py`
* do not implement `completeness.py`
* do not implement anything in `methods/`
* do not implement anything in `optim/`
* do not add batch support to `build_straight_path`
* do not add support for tuple/dict/custom model outputs
* do not introduce alternative aliases such as `step_delta`, `mu`, `nu`, `phi`, `df`, `d`, `path`, `weights`, or `scores`
* do not broaden scope beyond these three primitives and their tests

## Canonical naming rules

Continue to use the canonical names exactly as already established:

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

Local aliases are allowed only for indexed single-step views derived from canonical collections, such as:

* `path_point_k = path_points[k]`
* `path_delta_k = path_deltas[k]`

Do not use short mathematical aliases such as:

* `mu`
* `nu`
* `phi`
* `d`
* `df`
* `r`
* `path`
* `weights`
* `scores`

## Numerical constant

In `least_action_ig/utils/numerical.py`, ensure:

```python
DEFAULT_EPS: float = 1e-8
```

Do not hardcode `1e-8` repeatedly inside the three implemented primitives unless it is passed explicitly as `eps`.

---

# 1. Implement `compute_target_score`

## File

`least_action_ig/models/score.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python
compute_target_score(model: torch.nn.Module, input_tensor: torch.Tensor, target_index: int) -> torch.Tensor
```

## Required behavior

This function must:

* call `model(input_tensor)`
* require the model output to be a `torch.Tensor`
* require the model output shape to be rank 2: `[B, C]`
* require `target_index` to satisfy `0 <= target_index < C`
* return the per-sample raw target logits as a tensor of shape `[B]`
* not sum across the batch
* not apply softmax
* not apply log-softmax

## Validation behavior

Raise `ValueError` with a clear message if:

* the model output is not a `torch.Tensor`
* the model output rank is not 2
* the class dimension is empty
* `target_index` is out of range

## Examples of intended logic

```python
logits = model(input_tensor)         # shape [B, C]
target_scores = logits[:, target_index]   # shape [B]
return target_scores
```

## Docstring requirements

The docstring must explicitly state:

* this function returns **per-sample raw target logits**
* the caller is responsible for any later aggregation if a scalar is needed for gradient computation
* only plain tensor outputs of shape `[B, C]` are supported in this primitive implementation

---

# 2. Implement `build_straight_path`

## File

`least_action_ig/paths/straight.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python
build_straight_path(
    input_tensor: torch.Tensor,
    baseline_tensor: torch.Tensor,
    num_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

Return order must remain exactly:

1. `t_grid`
2. `path_points`
3. `path_deltas`

## Required behavior

This function must build the standard straight-line path between `baseline_tensor` and `input_tensor`.

### Important shape policy

This primitive supports **single-sample tensors only**.

That means:

* `input_tensor` must represent a single sample
* `baseline_tensor` must represent a single sample
* there is **no batch dimension** inside this function

Examples of allowed shapes:

* `[D]`
* `[C, H, W]`
* any non-empty single-sample tensor shape

### Required validation

Raise `ValueError` with a clear message if:

* `input_tensor.shape != baseline_tensor.shape`
* either tensor has zero elements
* `num_steps < 1`

## Required formulas

Let:

```text
input_delta = input_tensor - baseline_tensor
t_k = k / num_steps, for k = 0, ..., num_steps
path_points[k] = baseline_tensor + t_k * input_delta
path_deltas[k] = path_points[k + 1] - path_points[k]
```

## Required output shapes

If `input_tensor.shape == sample_shape`, then:

* `t_grid.shape == [num_steps + 1]`
* `path_points.shape == [num_steps + 1, *sample_shape]`
* `path_deltas.shape == [num_steps, *sample_shape]`

## Implementation requirements

Use PyTorch operations only.

The implementation should preserve:

* dtype
* device

The implementation should be vectorized rather than building Python lists of tensors unless needed for clarity.

A good implementation shape is:

```python
t_grid = torch.linspace(
    0.0,
    1.0,
    steps=num_steps + 1,
    device=input_tensor.device,
    dtype=input_tensor.dtype,
)
input_delta = input_tensor - baseline_tensor
view_shape = (num_steps + 1,) + (1,) * input_tensor.ndim
path_points = baseline_tensor.unsqueeze(0) + t_grid.view(view_shape) * input_delta.unsqueeze(0)
path_deltas = path_points[1:] - path_points[:-1]
```

If you use a different equivalent implementation, keep the same output shapes and semantics.

## Docstring requirements

The docstring must explicitly state:

* this primitive handles **single-sample** path construction only
* there is no batch dimension in `input_tensor` or `baseline_tensor`
* later callers may add a batch dimension when passing a single path point to the model

---

# 3. Implement `compute_step_metrics`

## File

`least_action_ig/metrics/step_metrics.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python
compute_step_metrics(
    step_scores: torch.Tensor,
    step_grads: torch.Tensor,
    path_deltas: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
```

Return order must remain exactly:

1. `pred_delta_f`
2. `actual_delta_f`
3. `lin_residual`
4. `step_fidelity`

## Shape contract

This primitive is for single-sample paths.

Required input shapes:

* `step_scores.shape == [num_steps + 1]`
* `step_grads.shape == [num_steps, *sample_shape]`
* `path_deltas.shape == [num_steps, *sample_shape]`

Required output shapes:

* `pred_delta_f.shape == [num_steps]`
* `actual_delta_f.shape == [num_steps]`
* `lin_residual.shape == [num_steps]`
* `step_fidelity.shape == [num_steps]`

## Required validation

Raise `ValueError` with a clear message if:

* `step_scores.ndim != 1`
* `step_grads.ndim < 2`
* `path_deltas.ndim != step_grads.ndim`
* `step_grads.shape != path_deltas.shape`
* `step_scores.shape[0] != step_grads.shape[0] + 1`

## Required formulas

For each step `k`:

```text
pred_delta_f[k] = <step_grads[k], path_deltas[k]>
actual_delta_f[k] = step_scores[k + 1] - step_scores[k]
lin_residual[k] = actual_delta_f[k] - pred_delta_f[k]
step_fidelity[k] = pred_delta_f[k] / (actual_delta_f[k] + eps)
```

## Inner-product implementation rule

Use elementwise multiplication, then flatten all feature dimensions starting from dimension 1, then sum along dimension 1.

Equivalent target implementation:

```python
pred_delta_f = (step_grads * path_deltas).flatten(start_dim=1).sum(dim=1)
```

Use exactly this flattening convention for consistency.

## Docstring requirements

The docstring must explicitly state:

* `pred_delta_f` is the gradient-predicted output change
* `actual_delta_f` is the actual output change
* `lin_residual` is `actual_delta_f - pred_delta_f`
* `step_fidelity` is computed as `pred_delta_f / (actual_delta_f + eps)`

---

# 4. Test requirements

Use `pytest` only.

Tests must be CPU-only and use `torch.float32`.

Use `torch.allclose` for floating-point comparisons.

## `tests/test_interfaces.py`

Add or update tests to verify that:

* `compute_target_score` exists
* `build_straight_path` exists
* `compute_step_metrics` exists
* `DEFAULT_EPS` exists and equals `1e-8`

Do not make this file depend on unimplemented modules outside the allowed scope.

## `tests/test_shapes.py`

Add focused tests for implemented behavior.

### Required test: `compute_target_score` with dummy model

Create a minimal dummy model returning deterministic logits of shape `[B, C]`.

Test that:

* `compute_target_score` returns shape `[B]`
* it selects the correct class index
* returned values match expected raw logits

### Required validation tests for `compute_target_score`

Test that `ValueError` is raised if:

* model output is not a tensor
* model output rank is not 2
* `target_index` is negative or out of range

### Required test: `build_straight_path`

Use a small exact example such as:

```python
input_tensor = torch.tensor([1.0, 3.0], dtype=torch.float32)
baseline_tensor = torch.tensor([0.0, 1.0], dtype=torch.float32)
num_steps = 2
```

Expected:

* `t_grid == [0.0, 0.5, 1.0]`
* `path_points == [[0.0, 1.0], [0.5, 2.0], [1.0, 3.0]]`
* `path_deltas == [[0.5, 1.0], [0.5, 1.0]]`

Use `torch.allclose`.

### Required validation tests for `build_straight_path`

Test that `ValueError` is raised if:

* shapes mismatch
* tensor has zero elements
* `num_steps < 1`

### Required test: `compute_step_metrics`

Use a small exact example:

```python
step_scores = torch.tensor([0.0, 2.0, 5.0], dtype=torch.float32)
step_grads = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
path_deltas = torch.tensor([[0.5, 1.0], [1.0, 0.5]], dtype=torch.float32)
eps = 1e-8
```

Expected:

* `pred_delta_f == [2.5, 5.0]`
* `actual_delta_f == [2.0, 3.0]`
* `lin_residual == [-0.5, -2.0]`
* `step_fidelity == [1.25, 5.0 / 3.0]`

Use `torch.allclose`.

### Required validation tests for `compute_step_metrics`

Test that `ValueError` is raised for:

* non-1D `step_scores`
* mismatched `step_grads` and `path_deltas` shapes
* invalid step count relation where `len(step_scores) != num_steps + 1`

## `tests/test_smoke.py`

Update smoke tests so they no longer expect `NotImplementedError` from the three newly implemented primitives.

It is acceptable to:

* remove or rewrite old smoke assertions for these functions
* keep smoke expectations for still-unimplemented functions elsewhere

Do not delete useful smoke coverage for unimplemented modules outside the allowed scope.

---

# 5. Style and implementation rules

* keep implementations explicit and readable
* preserve dtype and device where applicable
* do not add extra dependencies
* do not add optional branches for future model output formats
* do not over-engineer helper abstractions
* do not change signatures from Prompt 1
* do not modify return orders from Prompt 1

---

# 6. Expected end state

After this edit:

* `compute_target_score` is fully implemented and validated
* `build_straight_path` is fully implemented and validated for single-sample inputs
* `compute_step_metrics` is fully implemented and validated
* `DEFAULT_EPS` is defined as `1e-8`
* tests cover exact-value cases and validation failures for these primitives
* all other major modules remain scaffold-only

Only implement exactly this scope.
