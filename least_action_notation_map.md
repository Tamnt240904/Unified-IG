# Least-Action Movement IG — Canonical Notation Map for Codex

Mục đích của file này là làm **single source of truth** cho Codex agent khi viết hoặc sửa code.
Mỗi ký hiệu toán học chỉ map sang **một** tên Python canonical.

## Global naming rules

1. Mỗi ký hiệu toán học có đúng **một** tên Python canonical.
2. Không dùng alias song song trong code mới.
3. Tên collection và tên phần tử đơn lẻ phải nhất quán:
   - collection: số nhiều, ví dụ `path_points`, `path_deltas`
   - single item tại step `k`: truy cập bằng indexing, ví dụ `path_points[k]`, `path_deltas[k]`
4. Không dùng tên mơ hồ như:
   - `d`, `df`, `r`, `weights`, `scores`, `path`
5. Nếu paper dùng cùng một ký hiệu ở hai ngữ cảnh khác nhau, tách bằng tên Python khác nhau theo ngữ cảnh.

---

## Canonical mapping table

| Mathematical symbol | Canonical Python name | Type / shape | Meaning |
|---|---|---|---|
| `f` | `score_fn` | callable | Scalar target score function |
| `x` | `input_tensor` | tensor, shape `[C,H,W]` or `[D]` | Input to explain |
| `x'` | `baseline_tensor` | tensor, same shape as `input_tensor` | Baseline input |
| `n` | `flat_dim` | int | Flattened input dimension |
| `t_k` | `t_grid[k]` | scalar tensor / float | Time point at step `k` |
| `{t_k}_{k=0}^N` | `t_grid` | tensor, shape `[N+1]` | Discrete time grid |
| `gamma` | `path_points` | tensor, shape `[N+1, ...]` | Discrete path representation |
| `gamma(t_k)` | `path_points[k]` | tensor, same shape as input | Path point at step `k` |
| `Delta x = x - x'` | `input_delta` | tensor, same shape as input | Total displacement |
| `Delta gamma_k` | `path_deltas[k]` | tensor, same shape as input | Path displacement at step `k` |
| `{Delta gamma_k}_{k=0}^{N-1}` | `path_deltas` | tensor, shape `[N, ...]` | All step displacements |
| `f(gamma(t_k))` | `step_scores[k]` | scalar tensor | Target score at step `k` |
| `{f(gamma(t_k))}` | `step_scores` | tensor, shape `[N+1]` | Target scores along path |
| `nabla f(gamma(t_k))` | `step_grads[k]` | tensor, same shape as input | Gradient at step `k` |
| `{nabla f(gamma(t_k))}` | `step_grads` | tensor, shape `[N, ...]` or `[N+1, ...]` | Gradients along path |
| `d_k` | `pred_delta_f[k]` | scalar tensor | Gradient-predicted output change |
| `{d_k}` | `pred_delta_f` | tensor, shape `[N]` | Predicted output changes |
| `Delta f_k` | `actual_delta_f[k]` | scalar tensor | Actual output change |
| `{Delta f_k}` | `actual_delta_f` | tensor, shape `[N]` | Actual output changes |
| `r_k` | `lin_residual[k]` | scalar tensor | Linearization residual |
| `{r_k}` | `lin_residual` | tensor, shape `[N]` | Residuals over steps |
| `phi_k` | `step_fidelity[k]` | scalar tensor | Step fidelity |
| `{phi_k}` | `step_fidelity` | tensor, shape `[N]` | Step fidelities |
| `mu_k` | `step_weights[k]` | scalar tensor | Attribution measure weight |
| `{mu_k}` | `step_weights` | tensor, shape `[N]` | Attribution measure |
| `nu_k` | `effective_weights[k]` | scalar tensor | Effective measure weight |
| `{nu_k}` | `effective_weights` | tensor, shape `[N]` | Effective measure |
| `bar(phi)_nu` | `phi_mean` | scalar tensor | Weighted mean fidelity |
| `Var_nu(phi)` | `phi_var` | scalar tensor | Weighted variance of fidelity |
| `CV^2(phi)` | `phi_cv2` | scalar tensor | Squared coefficient of variation |
| `Q(gamma, mu)` | `quality_score` | scalar tensor | Attribution quality metric |
| `c_hat_{i,k}` | `step_contribs[k]` | tensor, same shape as input | Feature-wise contribution at step `k` |
| `{c_hat_{i,k}}` | `step_contribs` | tensor, shape `[N, ...]` | Per-step contributions |
| `A_i` | `attributions` | tensor, same shape as input | Final attribution map |
| `epsilon` | `eps` | float | Numerical stability constant |
| `G` | `num_groups` | int | Number of feature groups |
| `g(i)` | `feature_to_group[i]` | int | Group index for feature `i` |
| `{g(i)}` | `feature_to_group` | tensor / array | Feature-to-group assignment |
| `V` | `velocity_matrix` | tensor, shape `[G,N]` | Group velocity schedule |
| `ell^(V)` | `velocity_logits` | trainable tensor, shape `[G,N]` | Unconstrained logits for path optimization |
| `ell^(mu)` | `measure_logits` | trainable tensor, shape `[N]` | Unconstrained logits for measure optimization |
| `tau` | `entropy_reg` | float | Entropy regularization coefficient |
| `S` | `num_alt_iters` | int | Number of alternating optimization rounds |

---

## Canonical function names

| Role | Canonical Python function name |
|---|---|
| Compute scalar target score | `compute_target_score` |
| Build straight-line path | `build_straight_path` |
| Build path from velocity schedule | `build_velocity_path` |
| Evaluate target scores along path | `evaluate_path_scores` |
| Compute gradients along path | `compute_path_gradients` |
| Compute `d_k`, `Delta f_k`, `r_k`, `phi_k` | `compute_step_metrics` |
| Compute `nu` from `mu` and `Delta f_k` | `compute_effective_weights` |
| Compute `phi_mean`, `phi_var`, `phi_cv2`, `quality_score` | `compute_quality_metrics` |
| Optimize measure weights | `optimize_measure` |
| Optimize path schedule | `optimize_path` |
| Compute final attributions | `compute_attributions` |
| Rescale attributions for completeness | `rescale_for_completeness` |
| Run selected attribution method end-to-end | `run_attribution_method` |

---

## Canonical method names

| Method in paper | Canonical mode string |
|---|---|
| Standard IG | `"ig"` |
| IDGI | `"idgi"` |
| Guided IG | `"guided_ig"` |
| Measure-Optimized | `"measure_opt"` |
| Joint Optimization | `"joint_opt"` |

---

## Canonical output dictionary keys

```python
{
    "attributions": ...,
    "path_points": ...,
    "path_deltas": ...,
    "step_scores": ...,
    "step_grads": ...,
    "pred_delta_f": ...,
    "actual_delta_f": ...,
    "lin_residual": ...,
    "step_fidelity": ...,
    "step_weights": ...,
    "effective_weights": ...,
    "phi_mean": ...,
    "phi_var": ...,
    "phi_cv2": ...,
    "quality_score": ...,
    "completeness_error": ...,
}
```

---

## Hard constraints for Codex agent

Codex agent must follow all rules below when editing or generating code for this project.

### 1. Single-name policy
- Never introduce a second Python name for a symbol that already has a canonical name here.
- Example:
  - use `path_deltas`
  - do **not** introduce `step_delta`

### 2. Path representation policy
- The canonical path representation is **discrete**:
  - full path: `path_points`
  - step displacement collection: `path_deltas`
- If a callable path is needed internally, it must be derived from `path_points`, not replace it as the main representation.

### 3. Time-grid policy
- full discrete grid: `t_grid`
- single element: `t_grid[k]`
- do **not** create a competing collection name such as `t_values`

### 4. Measure/path logits policy
- use `measure_logits` only for the logits that generate `step_weights`
- use `velocity_logits` only for the logits that generate `velocity_matrix`
- do **not** overload one variable for both purposes

### 5. Metrics policy
- `phi_var` means exactly `Var_nu(phi)`
- `phi_cv2` means exactly `CV^2(phi)`
- `quality_score` means exactly `Q(gamma, mu)`

### 6. Output naming policy
- final feature attribution tensor must be named `attributions`
- per-step feature contributions must be named `step_contribs`
- final scalar metric must be named `quality_score`

---

## Names that must not appear in new code

Do not introduce these names in new or refactored code:

- `step_delta`
- `x_k`
- `x_baseline`
- `mu`
- `nu`
- `phi`
- `weights`
- `scores`
- `path`
- `df`
- `dk`
- `deltaf`
- `var_phi`
- `cv2_phi`

If mathematical aliases are needed in comments, write them only in comments, not as executable variable names.

---

## Minimal canonical examples

### Time grid
```python
t_grid = torch.linspace(0.0, 1.0, steps=num_steps + 1)
```

### Path tensors
```python
path_points = build_straight_path(input_tensor, baseline_tensor, num_steps)
path_deltas = path_points[1:] - path_points[:-1]
```

### Step metrics
```python
pred_delta_f = (step_grads * path_deltas).flatten(1).sum(dim=1)
actual_delta_f = step_scores[1:] - step_scores[:-1]
lin_residual = actual_delta_f - pred_delta_f
step_fidelity = pred_delta_f / (actual_delta_f + eps)
```

### Effective weights
```python
effective_weights = step_weights * actual_delta_f.pow(2)
effective_weights = effective_weights / (effective_weights.sum() + eps)
```

### Quality metrics
```python
phi_mean = (effective_weights * step_fidelity).sum()
phi_var = (effective_weights * (step_fidelity - phi_mean).pow(2)).sum()
phi_cv2 = phi_var / (phi_mean.pow(2) + eps)
quality_score = 1.0 / (1.0 + phi_cv2)
```

### Final attributions
```python
step_contribs = (
    step_weights.view(-1, *([1] * (path_deltas.ndim - 1)))
    * step_grads
    * path_deltas
)
attributions = step_contribs.sum(dim=0)
```

---

## One-line summary

For this project, the canonical naming backbone is:

- `input_tensor`, `baseline_tensor`, `input_delta`
- `t_grid`, `path_points`, `path_deltas`
- `step_scores`, `step_grads`
- `pred_delta_f`, `actual_delta_f`, `lin_residual`, `step_fidelity`
- `step_weights`, `effective_weights`
- `phi_mean`, `phi_var`, `phi_cv2`, `quality_score`
- `measure_logits`, `velocity_logits`, `velocity_matrix`
- `step_contribs`, `attributions`