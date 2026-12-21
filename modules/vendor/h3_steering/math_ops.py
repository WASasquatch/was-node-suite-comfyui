"""Pure float64/float32 tensor math helpers shared across v3 extraction, holds, and Pole-A erasure."""

from __future__ import annotations

import math
from typing import Sequence

import torch

from .constants import ERASURE_MATCH_TAU, ERASURE_MAX_RANK, ERASURE_RIDGE_REL


def _check_pair_tensors(
    a: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if a.ndim != 2 or b.ndim != 2 or a.shape != b.shape:
        raise ValueError(
            f"a and b must be 2D tensors of identical shape [n, d], got {tuple(a.shape)} and {tuple(b.shape)}"
        )
    n, d = a.shape
    if n < 1 or d < 1:
        raise ValueError(f"a and b must be non-empty [n, d], got {tuple(a.shape)}")
    a64 = a.detach().to(dtype=torch.float64)
    b64 = b.detach().to(dtype=torch.float64)
    if not bool(torch.isfinite(a64).all()) or not bool(torch.isfinite(b64).all()):
        raise ValueError("a and b must contain only finite values")

    if weights is None:
        w64 = torch.ones(n, dtype=torch.float64, device=a64.device)
    else:
        w_t = (
            weights
            if isinstance(weights, torch.Tensor)
            else torch.as_tensor(weights, dtype=torch.float64, device=a64.device)
        )
        if w_t.ndim != 1 or w_t.shape[0] != n:
            raise ValueError(f"weights must have shape [{n}], got {tuple(w_t.shape)}")
        w64 = w_t.detach().to(device=a64.device, dtype=torch.float64)
        if not bool(torch.isfinite(w64).all()) or bool((w64 == 0).any()):
            raise ValueError("weights must be finite and non-zero")
    return a64, b64, w64


def mean_difference(
    a: torch.Tensor,
    b: torch.Tensor,
    weights: torch.Tensor | None = None,
    *,
    unit_mean: bool = False,
) -> torch.Tensor:
    a64, b64, w64 = _check_pair_tensors(a, b, weights)
    diffs = b64 - a64
    denom = w64.abs().sum()
    if not unit_mean:
        vec = (w64[:, None] * diffs).sum(dim=0) / denom
        return vec.to(dtype=torch.float32)

    norms = torch.linalg.vector_norm(diffs, dim=-1)
    if bool((norms <= 1e-12).any()):
        raise ValueError("cannot compute unit_mean: at least one pair difference has zero norm")
    unit_diffs = diffs / norms[:, None]
    mean_dir = (w64[:, None] * unit_diffs).sum(dim=0) / denom
    mean_norm = (w64.abs() * norms).sum() / denom
    vec = mean_dir * mean_norm
    return vec.to(dtype=torch.float32)


def hold_basis(
    hold_a: torch.Tensor,
    hold_b: torch.Tensor,
    groups: Sequence[str],
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    a64, b64, w64 = _check_pair_tensors(hold_a, hold_b, weights)
    m, _d = a64.shape
    if len(groups) != m:
        raise ValueError(f"groups length ({len(groups)}) must match hold_a rows ({m})")

    ordered_groups: list[str] = []
    group_indices: dict[str, list[int]] = {}
    for idx, g in enumerate(groups):
        if not isinstance(g, str) or not g.strip():
            raise ValueError(f"groups[{idx}] must be a non-empty string")
        if g not in group_indices:
            ordered_groups.append(g)
            group_indices[g] = []
        group_indices[g].append(idx)

    basis_rows: list[torch.Tensor] = []
    for g in ordered_groups:
        idxs = group_indices[g]
        ga = a64[idxs]
        gb = b64[idxs]
        gw = w64[idxs]
        vec = (gw[:, None] * (gb - ga)).sum(dim=0) / gw.abs().sum()
        raw_norm = float(torch.linalg.vector_norm(vec).item())
        if raw_norm <= 1e-12:
            raise ValueError(
                f"hold group {g!r} direction is zero or colinear with earlier hold groups"
            )
        for _pass in range(2):
            for u in basis_rows:
                vec = vec - torch.dot(vec, u) * u
        norm = torch.linalg.vector_norm(vec)
        if float(norm) <= max(1e-12, 1e-5 * raw_norm):
            raise ValueError(
                f"hold group {g!r} direction is zero or colinear with earlier hold groups"
            )
        basis_rows.append(vec / norm)

    return torch.stack(basis_rows, dim=0).to(dtype=torch.float32)


def project_out(v: torch.Tensor, basis: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    if v.ndim != 1:
        raise ValueError(f"v must be a 1D tensor [d], got shape {tuple(v.shape)}")
    d = v.shape[0]
    if basis.ndim != 2 or basis.shape[1] != d:
        raise ValueError(f"basis must have shape [k, {d}], got {tuple(basis.shape)}")
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or not (0.0 <= alpha_f <= 2.0):
        raise ValueError(f"alpha must be finite and in [0.0, 2.0], got {alpha!r}")

    v64 = v.detach().to(dtype=torch.float64)
    b64 = basis.detach().to(device=v64.device, dtype=torch.float64)
    if not bool(torch.isfinite(v64).all()) or not bool(torch.isfinite(b64).all()):
        raise ValueError("v and basis must contain only finite values")

    if basis.shape[0] == 0 or alpha_f == 0.0:
        return v64.to(dtype=torch.float32)

    ortho_rows: list[torch.Tensor] = []
    for row in b64:
        u = row.clone()
        for _pass in range(2):
            for prev in ortho_rows:
                u = u - torch.dot(u, prev) * prev
        nrm = torch.linalg.vector_norm(u)
        if float(nrm) > 1e-12:
            ortho_rows.append(u / nrm)

    for u in ortho_rows:
        v64 = v64 - alpha_f * torch.dot(v64, u) * u
    return v64.to(dtype=torch.float32)


def build_pole_a_erasure(
    a_spans: Sequence[torch.Tensor],
    b_spans: Sequence[torch.Tensor],
    weights: Sequence[float] | None = None,
    *,
    hold_basis: torch.Tensor | None = None,
    max_rank: int = ERASURE_MAX_RANK,
    ridge_rel: float = ERASURE_RIDGE_REL,
    tau: float = ERASURE_MATCH_TAU,
    contrastive_alpha: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Build float32 `(erasure.mu_d [D], erasure.vr [r, D], erasure.diag [r])` from unpooled
    per-pair span rows `(A_p, B_p)`.
    """
    if not a_spans or len(a_spans) != len(b_spans):
        return None
    w_list = [1.0] * len(a_spans) if weights is None else [float(w) for w in weights]
    if len(w_list) != len(a_spans):
        raise ValueError("build_pole_a_erasure: weights length mismatch")
    c_alpha = float(contrastive_alpha)
    if not math.isfinite(c_alpha) or c_alpha < 0.0:
        raise ValueError(f"contrastive_alpha must be finite and >= 0.0, got {contrastive_alpha!r}")

    a_all_list: list[torch.Tensor] = []
    b_all_list: list[torch.Tensor] = []
    d_sum: torch.Tensor | None = None
    w_tok_total = 0.0
    for a_p, b_p, wp in zip(a_spans, b_spans, w_list):
        if a_p.ndim != 2 or b_p.ndim != 2 or a_p.shape[0] < 1 or b_p.shape[0] < 1:
            continue
        a64 = a_p.detach().to(device="cpu", dtype=torch.float64)
        b64 = b_p.detach().to(device="cpu", dtype=torch.float64)
        a_u = a64 / torch.linalg.vector_norm(a64, dim=-1, keepdim=True).clamp(min=1e-12)
        b_u = b64 / torch.linalg.vector_norm(b64, dim=-1, keepdim=True).clamp(min=1e-12)
        p_mat = torch.softmax((a_u @ b_u.T) / float(tau), dim=-1)
        d_p = p_mat @ b64 - a64
        a_all_list.append(a64)
        b_all_list.append(b64)
        w_eff = abs(float(wp)) if float(wp) != 0.0 else 1.0
        contrib = w_eff * d_p.sum(dim=0)
        d_sum = contrib if d_sum is None else (d_sum + contrib)
        w_tok_total += w_eff * float(a64.shape[0])

    if not a_all_list or d_sum is None or w_tok_total <= 0.0:
        return None
    a_all = torch.cat(a_all_list, dim=0)
    b_all = torch.cat(b_all_list, dim=0)
    if a_all.shape[0] < 2:
        return None

    mu_d = d_sum / w_tok_total
    a_c = a_all - a_all.mean(dim=0, keepdim=True)
    b_c = b_all - b_all.mean(dim=0, keepdim=True)
    if hold_basis is not None and hold_basis.numel() > 0:
        bh = hold_basis.detach().to(device="cpu", dtype=torch.float64)
        mu_d = mu_d - (mu_d @ bh.T) @ bh
        a_c = a_c - (a_c @ bh.T) @ bh
        b_c = b_c - (b_c @ bh.T) @ bh

    mu_norm = float(torch.linalg.vector_norm(mu_d).item())
    if not math.isfinite(mu_norm) or mu_norm <= 1e-12:
        return None

    if c_alpha > 0.0 and b_c.shape[0] >= 2:
        joint = torch.cat([a_c, b_c], dim=0)
        _uj, sj, vhj = torch.linalg.svd(joint, full_matrices=False)
        if sj.numel() == 0 or float(sj[0].item()) <= 1e-12:
            return None
        q_keep = sj > 1e-9 * sj[0]
        q_mat = vhj[q_keep]
        aq = a_c @ q_mat.T
        bq = b_c @ q_mat.T
        cov_a = (aq.T @ aq) / float(a_c.shape[0])
        cov_b = (bq.T @ bq) / float(b_c.shape[0])
        c_mat = cov_a - c_alpha * cov_b
        c_mat = 0.5 * (c_mat + c_mat.T)
        evals, evecs = torch.linalg.eigh(c_mat)
        order = torch.argsort(evals, descending=True)
        evals = evals[order]
        evecs = evecs[:, order]
        if evals.numel() == 0 or float(evals[0].item()) <= 1e-12:
            c_alpha = 0.0
        else:
            pos_keep = evals > 1e-9 * evals[0]
            n_pos = int(pos_keep.sum().item())
            r = min(int(max_rank), n_pos)
            if r < 1:
                c_alpha = 0.0
            else:
                vr = (evecs[:, :r].T @ q_mat).contiguous()
                vr_q, _ = torch.linalg.qr(vr.T, mode="reduced")
                vr = vr_q.T.contiguous()
                lam = float(ridge_rel) * float(evals[0].item())
                ev_top = evals[:r]
                diag = (ev_top / (ev_top + lam)).clamp(0.0, 1.0).contiguous()
                return (
                    mu_d.to(dtype=torch.float32).contiguous(),
                    vr.to(dtype=torch.float32).contiguous(),
                    diag.to(dtype=torch.float32).contiguous(),
                )

    _u, s_vals, vh = torch.linalg.svd(a_c, full_matrices=False)
    if s_vals.numel() == 0 or float(s_vals[0].item()) <= 1e-12:
        return None
    n_pos = int((s_vals > 1e-9 * s_vals[0]).sum().item())
    r = min(int(max_rank), n_pos)
    if r < 1:
        return None
    vr = vh[:r].contiguous()
    lam = float(ridge_rel) * float(s_vals[0].item() ** 2)
    s_sq = s_vals[:r] ** 2
    diag = (s_sq / (s_sq + lam)).clamp(0.0, 1.0).contiguous()
    return (
        mu_d.to(dtype=torch.float32).contiguous(),
        vr.to(dtype=torch.float32).contiguous(),
        diag.to(dtype=torch.float32).contiguous(),
    )


def orthogonalize_erasure_against_holds(
    vr: torch.Tensor,
    diag: torch.Tensor,
    hold_vecs: Sequence[torch.Tensor],
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Attenuate or project `hold_vecs` out of symmetric erasure operator `Vr^T diag Vr`
    while preserving orthonormality of `Vr` and `[0, 1]` bounds on `diag` via thin SVD."""
    a = min(1.0, max(0.0, float(alpha)))
    if a <= 0.0 or not hold_vecs or vr.ndim != 2 or vr.shape[0] < 1:
        return vr, diag
    basis_rows: list[torch.Tensor] = []
    for hv in hold_vecs:
        u = hv.detach().to(device="cpu", dtype=torch.float64).flatten().clone()
        for _ in range(2):
            for prev in basis_rows:
                u = u - torch.dot(u, prev) * prev
        nrm = float(torch.linalg.vector_norm(u).item())
        if nrm > 1e-12:
            basis_rows.append(u / nrm)
    if not basis_rows:
        return vr, diag
    bh = torch.stack(basis_rows, dim=0)
    vr64 = vr.detach().to(device="cpu", dtype=torch.float64)
    d64 = diag.detach().to(device="cpu", dtype=torch.float64).clamp(0.0, 1.0)
    vr_proj = vr64 - a * ((vr64 @ bh.T) @ bh)
    m_mat = torch.sqrt(d64).unsqueeze(-1) * vr_proj
    _u, s_vals, vh = torch.linalg.svd(m_mat, full_matrices=False)
    d_new = (s_vals ** 2).clamp(0.0, 1.0)
    keep = d_new > 1e-9
    if not bool(keep.any()):
        return None
    return (
        vh[keep].to(dtype=torch.float32).contiguous(),
        d_new[keep].to(dtype=torch.float32).contiguous(),
    )
