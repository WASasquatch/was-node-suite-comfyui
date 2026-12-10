"""Paged attention on the GPU: each block of query rows reads the key rows one table row lists.

Queries, keys and values are read in place through their row and head strides, counted in elements.
"""

import triton
import triton.language as tl

__all__ = ["paged_attention"]


@triton.jit
def paged_attention(Q, K, V, OUT, TABLE, COUNT, ROW, START, LENGTH, table_width,
                    q_row, q_head, k_row, k_head, v_row, v_head, scale,
                    HEADS: tl.constexpr, WIDTH: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    # One program is one block of query rows under one head.
    block = tl.program_id(0)
    head = tl.program_id(1)
    start = tl.load(START + block)
    length = tl.load(LENGTH + block)
    row = tl.load(ROW + block).to(tl.int64)
    count = tl.load(COUNT + row)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, WIDTH)
    rows_q = (start + offs_m).to(tl.int64)
    q_mask = offs_m < length
    q = tl.load(Q + rows_q[:, None] * q_row + head * q_head + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, WIDTH], dtype=tl.float32)
    table = TABLE + row * table_width
    for n in range(0, count, BLOCK_N):
        valid = (n + offs_n) < count
        keys = tl.load(table + n + offs_n, mask=valid, other=0).to(tl.int64)
        k = tl.load(K + keys[:, None] * k_row + head * k_head + offs_d[None, :])
        qk = tl.dot(q, tl.trans(k)) * scale
        qk = tl.where(valid[None, :], qk, float("-inf"))
        # The running maximum, sum and weighted values of one softmax over every listed key.
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.exp(qk - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(V + keys[:, None] * v_row + head * v_head + offs_d[None, :])
        acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new
    out = acc / l_i[:, None]
    tl.store(OUT + (rows_q[:, None] * HEADS + head) * WIDTH + offs_d[None, :], out.to(OUT.dtype.element_ty),
             mask=q_mask[:, None])
