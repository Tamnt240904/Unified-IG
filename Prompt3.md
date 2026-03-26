You are continuing a Python project scaffold for a PyTorch implementation of the Least-Action Movement Integrated Gradients paper.

This task is limited to implementing the next set of mathematical primitives in the metrics layer:

* `compute_effective_weights`
* `compute_quality_metrics`
* `compute_attributions`
* `rescale_for_completeness`
* `compute_completeness_error`

You must also add focused tests for these primitives.

## Scope of allowed edits

You may edit only these files:

```text id="0pg1v6"
least_action_ig/metrics/quality.py
least_action_ig/metrics/completeness.py
least_action_ig/utils/numerical.py
tests/test_shapes.py
tests/test_smoke.py
tests/test_interfaces.py
```

If import lines in those files need adjustment, do so. Do not edit any other files.

## Hard boundaries

You must do all of the following:

* implement the five functions listed above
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
* do not change any existing output schema
* do not implement anything in `methods/`
* do not implement anything in `optim/`
* do not implement anything in `paths/`
* do not implement anything in `models/`
* do not add extra return values such as `quality_score` or `step_contribs`
* do not introduce alternative aliases such as `mu`, `nu`, `phi`, `df`, `d`, `path`, `weights`, or `scores`
* do not broaden scope beyond these five primitives and their tests

## Canonical naming rules

Continue to use the canonical names exactly as already established:

* `step_weights`
* `effective_weights`
* `step_fidelity`
* `phi_mean`
* `phi_var`
* `phi_cv2`
* `step_grads`
* `path_deltas`
* `attributions`
* `input_score_delta`
* `completeness_error`

Local aliases are allowed only for indexed or shape-derived views from canonical collections, such as:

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

In `least_action_ig/utils/numerical.py`, keep:

```python id="gu6qlk"
DEFAULT_EPS: float = 1e-8
```

Do not hardcode `1e-8` repeatedly if `eps` is already passed explicitly.

---

# 1. Implement `compute_effective_weights`

## File

`least_action_ig/metrics/quality.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python id="2mephk"
compute_effective_weights(
    step_weights: torch.Tensor,
    actual_delta_f: torch.Tensor,
    eps: float,
) -> torch.Tensor
```

## Shape contract

Required input shapes:

* `step_weights.shape == [num_steps]`
* `actual_delta_f.shape == [num_steps]`

Required output shape:

* `effective_weights.shape == [num_steps]`

## Required validation

Raise `ValueError` with a clear message if:

* `step_weights.ndim != 1`
* `actual_delta_f.ndim != 1`
* `step_weights.shape != actual_delta_f.shape`

Do not require `step_weights` to already be a simplex.
Do not validate non-negativity or sum-to-one here.

## Required formula

Use the effective measure definition:

```text id="57t6hn"
effective_weights[k] = step_weights[k] * (actual_delta_f[k] ** 2)
effective_weights = effective_weights / (effective_weights.sum() + eps)
```

This means:

```python id="1im6wo"
effective_weights = step_weights * actual_delta_f.pow(2)
effective_weights = effective_weights / (effective_weights.sum() + eps)
return effective_weights
```

## Docstring requirements

The docstring must explicitly state:

* this function computes the effective measure from `step_weights` and `actual_delta_f`
* this implementation normalizes using `sum + eps`
* this function does not enforce that `step_weights` already lies on a simplex

---

# 2. Implement `compute_quality_metrics`

## File

`least_action_ig/metrics/quality.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python id="dhukld"
compute_quality_metrics(
    effective_weights: torch.Tensor,
    step_fidelity: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]
```

Return order must remain exactly:

1. `phi_mean`
2. `phi_var`
3. `phi_cv2`

## Shape contract

Required input shapes:

* `effective_weights.shape == [num_steps]`
* `step_fidelity.shape == [num_steps]`

Required outputs:

* `phi_mean`: scalar tensor
* `phi_var`: scalar tensor
* `phi_cv2`: scalar tensor

## Required validation

Raise `ValueError` with a clear message if:

* `effective_weights.ndim != 1`
* `step_fidelity.ndim != 1`
* `effective_weights.shape != step_fidelity.shape`

## Required formulas

Use:

```text id="s4m8em"
phi_mean = sum_k effective_weights[k] * step_fidelity[k]
phi_var = sum_k effective_weights[k] * (step_fidelity[k] - phi_mean)^2
phi_cv2 = phi_var / (phi_mean^2 + eps)
```

Equivalent implementation target:

```python id="l6c9ep"
phi_mean = (effective_weights * step_fidelity).sum()
phi_var = (effective_weights * (step_fidelity - phi_mean).pow(2)).sum()
phi_cv2 = phi_var / (phi_mean.pow(2) + eps)
return phi_mean, phi_var, phi_cv2
```

## Important note

Do **not** change the signature to return `quality_score`.
Do **not** return a fourth value.

The docstring may mention that downstream code can compute:

```text id="fj8eod"
quality_score = 1 / (1 + phi_cv2)
```

but this function must return only:

* `phi_mean`
* `phi_var`
* `phi_cv2`

## Docstring requirements

The docstring must explicitly state:

* `phi_var` corresponds to `Var_nu(phi)`
* `phi_cv2` corresponds to `CV^2(phi)`
* `quality_score` is not returned by this function

---

# 3. Implement `compute_attributions`

## File

`least_action_ig/metrics/completeness.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python id="4mno9i"
compute_attributions(
    step_weights: torch.Tensor,
    step_grads: torch.Tensor,
    path_deltas: torch.Tensor,
) -> torch.Tensor
```

## Shape contract

This primitive is for single-sample paths.

Required input shapes:

* `step_weights.shape == [num_steps]`
* `step_grads.shape == [num_steps, *sample_shape]`
* `path_deltas.shape == [num_steps, *sample_shape]`

Required output shape:

* `attributions.shape == sample_shape`

## Required validation

Raise `ValueError` with a clear message if:

* `step_weights.ndim != 1`
* `step_grads.ndim < 2`
* `path_deltas.ndim != step_grads.ndim`
* `step_grads.shape != path_deltas.shape`
* `step_weights.shape[0] != step_grads.shape[0]`

## Required formula

Use the weighted attribution accumulation:

```text id="j1jmyu"
attributions = sum_k step_weights[k] * step_grads[k] * path_deltas[k]
```

## Required broadcasting rule

Do not hardcode image-specific view shapes like `(-1, 1, 1, 1)`.

Use a general broadcast shape based on tensor rank, equivalent to:

```python id="uz1mzb"
weight_shape = (step_weights.shape[0],) + (1,) * (step_grads.ndim - 1)
attributions = (
    step_weights.view(weight_shape) * step_grads * path_deltas
).sum(dim=0)
return attributions
```

## Important note

Do **not** change the signature to return `step_contribs`.
Do **not** return multiple values.

The function must return only:

* `attributions`

The docstring may mention the internal step contribution concept, but it must not expose it as an additional return value.

## Docstring requirements

The docstring must explicitly state:

* this function computes the final attribution tensor
* internal per-step contributions are implicitly `step_weights * step_grads * path_deltas`
* only the summed `attributions` tensor is returned

---

# 4. Implement `rescale_for_completeness`

## File

`least_action_ig/metrics/completeness.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python id="8t8a8r"
rescale_for_completeness(
    attributions: torch.Tensor,
    input_score_delta: torch.Tensor,
    eps: float,
) -> torch.Tensor
```

## Shape contract

Required inputs:

* `attributions.shape == sample_shape`
* `input_score_delta` is a scalar tensor, that is `input_score_delta.ndim == 0`

Required output:

* same shape as `attributions`

## Required validation

Raise `ValueError` with a clear message if:

* `attributions.numel() == 0`
* `input_score_delta.ndim != 0`

## Required formula

Use global rescaling:

```text id="63uyiv"
scale = input_score_delta / (attributions.sum() + eps)
rescaled_attributions = attributions * scale
```

Equivalent implementation target:

```python id="9knxgq"
scale = input_score_delta / (attributions.sum() + eps)
return attributions * scale
```

## Docstring requirements

The docstring must explicitly state:

* this function applies global rescaling so the summed attributions better match `input_score_delta`
* the scaling factor is computed from the full attribution sum
* the output shape matches the input attribution shape

---

# 5. Implement `compute_completeness_error`

## File

`least_action_ig/metrics/completeness.py`

## Required signature

Keep the existing public function name and signature. Do not rename it.

Expected function:

```python id="73jl8s"
compute_completeness_error(
    attributions: torch.Tensor,
    input_score_delta: torch.Tensor,
) -> torch.Tensor
```

## Shape contract

Required inputs:

* `attributions.shape == sample_shape`
* `input_score_delta` is a scalar tensor, that is `input_score_delta.ndim == 0`

Required output:

* `completeness_error`: scalar tensor

## Required validation

Raise `ValueError` with a clear message if:

* `attributions.numel() == 0`
* `input_score_delta.ndim != 0`

## Required formula

Use the **signed** completeness error:

```text id="9eqyv1"
completeness_error = attributions.sum() - input_score_delta
```

Equivalent implementation target:

```python id="ehnnl7"
return attributions.sum() - input_score_delta
```

Do **not** take the absolute value.

## Docstring requirements

The docstring must explicitly state:

* this is the signed completeness error
* downstream code may later take an absolute value if needed for reporting
* this primitive intentionally preserves the sign for debugging and analysis

---

# 6. Test requirements

Use `pytest` only.

Tests must be CPU-only and use `torch.float32`.

Use `torch.allclose` for floating-point comparisons.

## `tests/test_interfaces.py`

Add or update tests to verify that:

* `compute_effective_weights` exists
* `compute_quality_metrics` exists
* `compute_attributions` exists
* `rescale_for_completeness` exists
* `compute_completeness_error` exists

Do not make this file depend on unimplemented modules outside the allowed scope.

## `tests/test_shapes.py`

Add focused tests for implemented behavior.

### Required test: `compute_effective_weights`

Use:

```python id="wt16gu"
step_weights = torch.tensor([0.2, 0.8], dtype=torch.float32)
actual_delta_f = torch.tensor([1.0, 2.0], dtype=torch.float32)
eps = 1e-8
```

Expected:

```text id="5l0f4d"
unnormalized = [0.2, 3.2]
normalized = [0.05882353, 0.94117647]
```

Use `torch.allclose`.

### Required validation tests for `compute_effective_weights`

Test that `ValueError` is raised for:

* non-1D `step_weights`
* non-1D `actual_delta_f`
* shape mismatch

### Required test: `compute_quality_metrics`

Use:

```python id="h7j4n8"
effective_weights = torch.tensor([0.25, 0.75], dtype=torch.float32)
step_fidelity = torch.tensor([1.0, 3.0], dtype=torch.float32)
eps = 1e-8
```

Expected:

* `phi_mean = 2.5`
* `phi_var = 0.75`
* `phi_cv2 = 0.12`

Use `torch.allclose`.

### Required validation tests for `compute_quality_metrics`

Test that `ValueError` is raised for:

* non-1D `effective_weights`
* non-1D `step_fidelity`
* shape mismatch

### Required test: `compute_attributions`

Use:

```python id="qwlv2w"
step_weights = torch.tensor([0.25, 0.75], dtype=torch.float32)
step_grads = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
path_deltas = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32)
```

Expected:

* weighted step 0 contribution: `[2.5, 10.0]`
* weighted step 1 contribution: `[67.5, 120.0]`
* final `attributions = [70.0, 130.0]`

Use `torch.allclose`.

### Required validation tests for `compute_attributions`

Test that `ValueError` is raised for:

* non-1D `step_weights`
* `step_grads.ndim < 2`
* mismatched `step_grads` and `path_deltas` shapes
* mismatch between number of steps in `step_weights` and `step_grads`

### Required test: `rescale_for_completeness`

Use:

```python id="uoiv1m"
attributions = torch.tensor([2.0, 3.0], dtype=torch.float32)
input_score_delta = torch.tensor(10.0, dtype=torch.float32)
eps = 1e-8
```

Expected:

* attribution sum is `5.0`
* scale is `2.0`
* output is `[4.0, 6.0]`

Use `torch.allclose`.

### Required validation tests for `rescale_for_completeness`

Test that `ValueError` is raised for:

* empty `attributions`
* non-scalar `input_score_delta`

### Required test: `compute_completeness_error`

Use:

```python id="yc8anw"
attributions = torch.tensor([4.0, 6.0], dtype=torch.float32)
input_score_delta = torch.tensor(10.0, dtype=torch.float32)
```

Expected:

* `completeness_error == 0.0`

Also add a signed-error example, such as:

* `attributions = [3.0, 6.0]`
* `input_score_delta = 10.0`
* expected error `-1.0`

### Required validation tests for `compute_completeness_error`

Test that `ValueError` is raised for:

* empty `attributions`
* non-scalar `input_score_delta`

## `tests/test_smoke.py`

Update smoke tests so they no longer expect `NotImplementedError` from the five newly implemented primitives.

It is acceptable to:

* remove or rewrite old smoke assertions for these functions
* keep smoke expectations for still-unimplemented functions elsewhere

Do not delete useful smoke coverage for unimplemented modules outside the allowed scope.

---

# 7. Style and implementation rules

* keep implementations explicit and readable
* preserve dtype and device where applicable
* do not add extra dependencies
* do not over-engineer helper abstractions
* do not change signatures from Prompt 1
* do not modify return orders from Prompt 1
* do not add helper abstractions unless they are very small and clearly useful within allowed files

---

# 8. Expected end state

After this edit:

* `compute_effective_weights` is fully implemented and validated
* `compute_quality_metrics` is fully implemented and validated
* `compute_attributions` is fully implemented and validated
* `rescale_for_completeness` is fully implemented and validated
* `compute_completeness_error` is fully implemented and validated
* tests cover exact-value cases and validation failures for these primitives
* all other major modules outside the allowed scope remain unchanged

Only implement exactly this scope.
