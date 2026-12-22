# Frozen-trunk KVBridge contract

`xkv/deep_kv.py` provides a reference projection and read-only ownership API.
`hccomposer.hybrid_drafter` declares which expanded layers a drafter may write.
Neither API is wired into managed decode yet; this is not an acceleration claim.

## KV addresses are expanded indices

Looped passes share physical weights, not cache slots. With 24 physical layers,
loop `[6, 18)` and 3 passes, the expanded model has 48 KV slots. Expanded layer
30 uses physical weights 6 but KV slot 30. Expanded layer 42 uses physical
weights 18 but KV slot 42. The committed Inkling loop CPU receipt records
24 physical layers and 48 cache slots.

`kv_slot(expanded)` returns the expanded index. `physical_layer(expanded)`
returns weight/expert identity only: never use it to index KV. Each pass's
K/V can differ even when the physical weights are identical.

`FrozenTrunkKVBridge.read(expanded, trunk_k, trunk_v)` takes arrays from that
expanded slot. The caller is responsible for supplying the correct slot;
raw arrays do not encode their layer identity. Identity paths copy, projections
allocate independent outputs, and write/append always raise `FrozenTrunkError`.
No result aliases trunk buffers for mutation.

## Projection

A factor pair `P [src_dim, rank]`, `Q [rank, dst_dim]` maps the last axis.
The reference default specification rank is 64; the generic projector accepts
other positive ranks no larger than `min(src_dim, dst_dim)`. It rejects
nonfinite or all-zero factors, mismatched ranks and source dimensions, and keeps
read-only copies of the factors. These are adapter parameters, not trained
weights shipped by this change. The trunk stays frozen.

A side without a projector uses an independent copy. A production engine must
supply its own slot-aware cache reader, adapter loading, RoPE-compatible model
binding and target verification before enabling this path.

## Geometry and ownership

All geometry fields must be integers. An absent loop is all-zero; a declared
loop requires `0 <= start < end`, `count >= 1`, and expanded block end
`end + (count - 1) * (end - start) <= n_layers`. XKV checks the bound at
construction; composer checks it when building the declared-depth access plan.
An elastic-depth/no-loop model uses identity KV addresses too.

With `deep_kv_read` enabled, expanded layers below `deep_kv_floor` are private
and writable; layers at or above it are trunk-owned and read-only. Because
passes have distinct slots, this floor may split passes without aliasing.
The APIs declare/enforce access only when used by their caller.

## Memory scope

For rank 64 and 128-dimensional source/destination, factor storage is 64 KiB
per side in float32. Read outputs and projection temporaries also allocate;
the API does not enforce a whole-process 16 GiB budget. Unit tests use small
arrays and do not establish model memory consumption or inference performance.
