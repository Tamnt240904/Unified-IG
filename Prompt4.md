You are continuing a Python project scaffold for a PyTorch implementation of the Least-Action Movement Integrated Gradients paper.

This task is limited to implementing the path evaluation and gradient extraction primitives that connect the model to the previously implemented path and metrics primitives.

## Primary goal

Implement exactly these two public functions:

* `evaluate_path_scores`
* `compute_path_gradients`

You must also add focused tests for them.

## Scope of allowed edits

You may edit only these files:

```text
least_action_ig/evaluation/__init__.py
least_action_ig/evaluation/path_eval.py
tests/test_shapes.py
tests/test_smoke.py
tests/test_interfaces.py
```

If the `least_action_ig/evaluation/` package does not exist yet, create it with the two files listed above.

Do not edit any other files.

## Hard boundaries

You must do all of the following:

* create the new package `least_action_ig/evaluation/`
* implement `evaluate_path_scores`
* implement `compute_path_gradients`
* keep all canonical names unchanged
* add focused `pytest` tests for the implemented behavior
* use CPU-based tests with `torch.float32`
* use `torch.allclose` for floating-point comparison tests

You must not do any of the following:

* do not modify `methods/`
* do not modify `optim/`
* do not modify `metrics/`
* do not modify `models/`
* do not modify `paths/`
* do not implement a third public helper such as `evaluate_path`
* do not change any existing public function signature outside the allowed files
* do not add batching logic beyond treating `path_points` as a batch in `evaluate_path_scores`
* do not use Jacobian-based or `torch.func`-based batch gradient extraction
* do not change model training/eval state inside these functions
* do not introduce alternative aliases such as `mu`, `nu`, `phi`, `df`, `d`, `path`, `weights`, or `scores`

## Existing assumptions you must respect

The project already uses these conventions:

* `build_straight_path` produces a single-sample path with no batch dimension in the input sample shape
* `path_points.shape == [num_steps + 1, *sample_shape]`
* `compute_target_score(model, input_tensor, target_index)` expects a batched input and returns per-sample raw target logits of shape `[B]`

That means in this task:

* `path_points` should be treated as a batch of inputs when computing path scores
* gradients must be computed at `path_points[k]` for `k = 0, ..., num_steps - 1`
* therefore `step_grads.shape == [num_steps, *sample_shape]`

## Canonical naming rules

Use these canonical names exactly where applicable:

* `path_points`
* `step_scores`
* `step_grads`
* `target_index`

Local aliases are allowed only for indexed single-step views such as:

* `path_point_k = path_points[k]`

Do not introduce short mathematical aliases such as:

* `mu`
* `nu`
* `phi`
* `d`
* `df`
* `r`
* `path`
* `weights`
* `scores`

## File layout to create

Create:

```text
least_action_ig/evaluation/__init__.py
least_action_ig/evaluation/path_eval.py
```

## Public exports

In `least_action_ig/evaluation/__init__.py`, export:

* `evaluate_path_scores`
* `compute_path_gradients`

Do not export anything else from this package.

---

# 1. Implement `evaluate_path_scores`

## File

`least_action_ig/evaluation/path_eval.py`

## Required signature

Create exactly this public function:

```python
def evaluate_path_scores(
    model: torch.nn.Module,
    path_points: torch.Tensor,
    target_index: int,
) -> torch.Tensor:
```

## Required behavior

This function must:

* treat `path_points` as a batch of inputs
* call `compute_target_score(model, path_points, target_index)`
* return the resulting per-step target scores

## Shape contract

Input:

* `path_points.shape == [num_steps + 1, *sample_shape]`

Output:

* `step_scores.shape == [num_steps + 1]`

The leading dimension of `path_points` is the step dimension and is reused as the batch dimension for model evaluation.

## Required validation

Raise `ValueError` with a clear message if:

* `path_points.ndim < 2`
* `path_points.shape[0] < 2`

Do not add image-specific shape restrictions.
Do not require a specific number of feature dimensions beyond `ndim >= 2`.

## Implementation requirements

Use the already existing `compute_target_score` function from `least_action_ig.models.score`.

The intended implementation is conceptually:

```python
step_scores = compute_target_score(model, path_points, target_index)
return step_scores
```

No Python loop is needed here.

## Docstring requirements

The docstring must explicitly state:

* `path_points` is treated as a batch of inputs
* the returned tensor contains one target score per path point
* the leading dimension is the path step dimension

---

# 2. Implement `compute_path_gradients`

## File

`least_action_ig/evaluation/path_eval.py`

## Required signature

Create exactly this public function:

```python
def compute_path_gradients(
    model: torch.nn.Module,
    path_points: torch.Tensor,
    target_index: int,
) -> torch.Tensor:
```

## Required behavior

This function must compute gradients of the target score with respect to the input path points.

### Important gradient location rule

Gradients must be evaluated at:

* `path_points[k]` for `k = 0, ..., num_steps - 1`

That means:

* if `path_points.shape[0] == num_steps + 1`
* then `step_grads.shape[0] == num_steps`
* the final path point `path_points[-1]` is **not** used for gradient extraction here

## Shape contract

Input:

* `path_points.shape == [num_steps + 1, *sample_shape]`

Output:

* `step_grads.shape == [num_steps, *sample_shape]`

## Required validation

Raise `ValueError` with a clear message if:

* `path_points.ndim < 2`
* `path_points.shape[0] < 2`

Do not add image-specific shape restrictions.

## Required implementation strategy

Use a Python loop over the first `num_steps` path points.

For each step `k`:

1. take `path_point_k = path_points[k]`
2. create a detached leaf tensor with gradients enabled
3. add a batch dimension with `unsqueeze(0)`
4. call `compute_target_score(model, path_point_k_batched, target_index)` to get shape `[1]`
5. take the scalar element at index `0`
6. compute gradient with `torch.autograd.grad`
7. remove the batch dimension and collect the gradient tensor for that step

Use `torch.autograd.grad`, not `.backward()` and not Jacobian helpers.

### Expected pattern

An implementation equivalent to the following is acceptable:

```python
path_point_k = path_points[k].detach().clone().unsqueeze(0).requires_grad_(True)
target_score_k = compute_target_score(model, path_point_k, target_index)[0]
grad_k = torch.autograd.grad(target_score_k, path_point_k)[0][0]
```

Collect all `grad_k` tensors and stack them along dimension 0:

```python
step_grads = torch.stack(collected_step_grads, dim=0)
```

## Model mode policy

Do **not** call `model.eval()` or `model.train()` inside this function.
Do **not** save or restore training mode.
The caller is responsible for the model mode.

## Gradient context policy

Use `torch.enable_grad()` if needed to ensure gradients can be computed even if the outer caller disabled grad mode.

## Device and dtype policy

Preserve:

* device
* dtype

The returned `step_grads` tensor must be on the same device as `path_points`.

## Docstring requirements

The docstring must explicitly state:

* gradients are evaluated at `path_points[k]` for `k = 0, ..., num_steps - 1`
* the final path point is not included in `step_grads`
* `torch.autograd.grad` is used step-by-step
* the caller is responsible for the model mode

---

# 3. Tests

Use `pytest` only.

Tests must be CPU-only and use `torch.float32`.

Use `torch.allclose` for floating-point comparisons.

## `tests/test_interfaces.py`

Add or update tests to verify that:

* `least_action_ig.evaluation.path_eval` imports successfully
* `evaluate_path_scores` exists
* `compute_path_gradients` exists
* `least_action_ig.evaluation` re-exports both functions

Do not make this file depend on unrelated unimplemented modules.

## `tests/test_shapes.py`

Add focused tests using a deterministic dummy linear model.

### Required dummy model design

Use a simple PyTorch module that maps 2D inputs to 3 logits with fixed weights and bias.

For example, a linear map where the target class 1 logit is:

```text
class_1_logit = 2 * x0 + 3 * x1 + 1
```

You may implement this either by:

* explicitly constructing a linear layer and assigning weights/bias
* or by returning manually built logits in `forward`

Keep it deterministic and simple.

### Required test for `evaluate_path_scores`

Use:

```python
path_points = torch.tensor(
    [
        [0.0, 0.0],
        [1.0, 2.0],
        [2.0, 4.0],
    ],
    dtype=torch.float32,
)
target_index = 1
```

With the dummy model above, expected target scores are:

```text
[1.0, 9.0, 17.0]
```

Test that:

* `step_scores.shape == [3]`
* values match exactly via `torch.allclose`

### Required validation tests for `evaluate_path_scores`

Test that `ValueError` is raised for:

* `path_points.ndim < 2`
* fewer than 2 path points

### Required test for `compute_path_gradients`

Use the same dummy model and the same `path_points`.

Because class 1 logit is:

```text
2 * x0 + 3 * x1 + 1
```

the gradient with respect to input is constant:

```text
[2.0, 3.0]
```

Since gradients are computed only for the first `num_steps` path points and here `num_steps == 2`, expected:

* `step_grads.shape == [2, 2]`
* values equal:

```text
[
    [2.0, 3.0],
    [2.0, 3.0],
]
```

Use `torch.allclose`.

### Required validation tests for `compute_path_gradients`

Test that `ValueError` is raised for:

* `path_points.ndim < 2`
* fewer than 2 path points

## `tests/test_smoke.py`

Update smoke tests so they no longer expect `NotImplementedError` from:

* `evaluate_path_scores`
* `compute_path_gradients`

It is acceptable to:

* remove or rewrite old smoke assertions for these two functions
* keep smoke expectations for still-unimplemented modules elsewhere

Do not delete useful smoke coverage for unrelated unimplemented modules.

---

# 4. Style and implementation rules

* keep implementations explicit and readable
* preserve dtype and device where applicable
* do not add extra dependencies
* do not over-engineer helper abstractions
* do not add a third public helper
* do not change model mode inside the gradient function
* do not use Jacobian-based APIs
* do not change any previously established canonical interface

---

# 5. Expected end state

After this edit:

* `least_action_ig/evaluation/` exists
* `evaluate_path_scores` is fully implemented and validated
* `compute_path_gradients` is fully implemented and validated
* tests cover exact-value cases and validation failures for these primitives
* no unrelated modules are modified

Only implement exactly this scope.
