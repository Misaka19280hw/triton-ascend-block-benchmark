"""Deterministic CPU inputs and independent reference checks for serving kernel pairs."""


def serving20_inputs(n, spec, guard):
    gen = torch.Generator().manual_seed(seed + sum(map(ord, n)))
    buffers = {}
    for key, arg in spec["args"].items():
        if not isinstance(arg, dict):
            continue
        dtype = getattr(torch, arg["dtype"].split(".")[-1])
        shape, stride = arg["shape"], arg["stride"]
        assert len(shape) == len(stride) and all(a > 0 and b >= 0 for a, b in zip(shape, stride))
        count = 1 + sum((a - 1) * b for a, b in zip(shape, stride))
        assert 0 < count <= 600000000 and count == math.prod(shape)
        assert arg.get("storage_offset", 0) == 0
        slab = torch.full((count + 2 * guard,), 97, dtype=dtype)
        values = slab[guard:-guard]
        if dtype.is_floating_point:
            values.uniform_(0.016, 0.055, generator=gen)
            if key == "A_log":
                values.neg_()
            if key.lower() in ("rstd", "invstd", "denominator"):
                values.add_(1.0)
        else:
            data = spec["index_values"][key]
            if isinstance(data, list):
                assert len(data) == count
                values.copy_(torch.tensor(data, dtype=dtype))
            else:
                values.fill_(data)
        buffers[key] = slab
    return buffers


def recurrence_gold(args, get):
    assert args["HV"] == 8 and args["H"] in (4, 8)
    assert args["USE_INITIAL_STATE"] and not args["USE_QK_L2NORM_IN_KERNEL"]
    assert not args.get("IS_KDA", False)
    if args["IS_VARLEN"]:
        count = args["T"]
        assert args["B"] == 1
        assert torch.equal(get("cu_seqlens").long(), torch.arange(count + 1))
    else:
        count = args["B"]
        assert args["T"] == 1
    rows = get("h0_indices").long()
    valid = rows >= 0
    assert torch.equal(rows[valid], torch.arange(count)[valid])
    state = get("h0_source").double()
    active = state.clone()
    active[~valid] = 0
    x = get("a").double() + get("dt_bias").double()
    soft = torch.nn.functional.softplus(x, beta=args["softplus_beta"], threshold=args["softplus_threshold"])
    decay = torch.exp(-torch.exp(get("A_log").double()) * soft)
    active *= decay[..., None, None]
    def by_head(key):
        seq = get(key).reshape(count, args["H"], args["K"]).double()
        return seq.repeat_interleave(args["HV"] // args["H"], dim=1)
    k = by_head("k")
    q = by_head("q") * args["scale"]
    v = get("v").reshape(count, args["HV"], args["V"]).double() - (active * k[..., None]).sum(-2)
    v *= torch.sigmoid(get("b").double())[..., None]
    active += k[..., None] * v[..., None, :]
    out = (active * q[..., None]).sum(-2)
    state[valid] = active[valid]
    return {"h0_source": state, "o": out.reshape(args["o"]["shape"])}


def serving20_reference(spec, buffers, guard):
    args, symbol = spec["args"], spec["symbol"]

    def get(key):
        return buffers[key][guard:-guard].reshape(args[key]["shape"])

    if symbol == "_split_qkv_and_compute_local_qk_var_kernel":
        q, k, v = get("input_ptr").chunk(3, dim=1)
        assert args["q_cols"] == args["k_cols"] == q.shape[1]
        variance = torch.stack([q.double().square().mean(-1), k.double().square().mean(-1)], dim=1)
        return {"q_out_ptr": q, "k_out_ptr": k, "v_out_ptr": v, "qk_var_ptr": variance}
    if symbol == "token_bin_counts_and_mask_kernel":
        tokens = get("tokens_ptr").long()
        width = args["vocab_size"]
        assert args["tp_rank"] == 0 and args["SEQ_BLOCK"] == 256
        return {"bin_counts_ptr": torch.stack([torch.bincount(row[row < width], minlength=width) for row in tokens]).int()}
    if symbol == "prepare_inputs_padded_kernel":
        assert args["BLOCK_SIZE"] == 4
        end = get("query_start_loc_gpu_ptr")[1:]
        cu = get("cu_num_draft_tokens_ptr")
        count = torch.diff(cu, prepend=cu.new_zeros(1))
        accepted = get("valid_sampled_tokens_count_ptr")
        assert torch.all((accepted > 0) & (accepted <= count + 1))
        rejected = count + 1 - accepted
        return {"num_rejected_tokens_gpu_ptr": rejected, "token_indices_to_sample_ptr": end - rejected - 1}
    if symbol == "l1_norm_kernel":
        x = get("input_ptr").double()
        assert args["NUM_CORES"] == 56 and spec["grid"] == [56, 1, 1]
        assert x.shape == (args["batch_size"], args["hidden_size"])
        return {"output_ptr": x / x.sum(-1, keepdim=True)}
    if symbol == "_build_final_chunk_indices_kernel":
        offsets = get("update_chunk_offsets_ptr")
        assert len(offsets) == args["num_seqs"] + 1 and int(offsets[0]) == 0
        assert (offsets[1:] >= offsets[:-1]).all()
        return {"out_final_chunk_indices_ptr": offsets[1:] - 1}
    if symbol == "_clear_ssm_states_kernel":
        result = get("states_ptr").clone()
        result[~get("has_initial_state_ptr")] = 0
        return {"states_ptr": result}
    if symbol in ("fused_sigmoid_gating_delta_rule_update_npu_kernel", "fused_sigmoid_gating_delta_rule_update_kernel"):
        return recurrence_gold(args, get)
    if symbol == "_conv_state_rollback_kernel":
        x, steps, states = get("conv_states_ptr"), get("step_indices_ptr"), get("state_indices_ptr")
        result = x.clone()
        assert args["conv_window_size"] == 5 and args["draft_token_num"] == 3
        for step in (0, 1):
            idx = states[steps == step].long()
            result[:, idx, 2-step:, :] = x[:, idx, :3+step, :]
        return {"conv_states_ptr": result}
    if symbol == "experts_compute_identity_kernel":
        ix = get("expert_indices_ptr")
        scales = get("expert_scales_ptr")
        mask = ix >= args["num_experts"]
        assert args["identity_mask_value"] == 0
        x = get("hidden_states_ptr").float()
        weighted = x * scales.masked_fill(~mask, 0).sum(1, keepdim=True)
        return {"expert_indices_ptr": ix.masked_fill(mask, 0),
                "expert_scales_ptr": scales.masked_fill(mask, 0),
                "zero_result_ptr": weighted.bfloat16()}
    if symbol == "triton_rms_kernel":
        x = get("hidden_state_ptr").double()
        rms = torch.rsqrt((x * x).mean(-1, keepdim=True) + args["variance_epsilon"])
        return {"norm_output_ptr": x * rms}
    if symbol == "_layer_norm_fwd_1pass_kernel_npu":
        assert args["HAS_BIAS"] and not args["HAS_Z"] and not args["IS_RMS_NORM"]
        x = get("X").double()
        mean = x.mean(-1, keepdim=True)
        centered = x - mean
        inv = torch.rsqrt(centered.square().mean(-1, keepdim=True) + args["eps"])
        return {"Mean": mean.flatten(), "Rstd": inv.flatten(),
                "Y": centered * inv * get("W").double() + get("B").double()}
    if symbol in ("l2norm_fwd_kernel_opt", "l2norm_fwd_kernel2_loop"):
        k, v = ("x", "y") if "x" in args else ("X", "Y")
        x = get(k).double()
        return {v: x * torch.rsqrt(x.square().sum(-1, keepdim=True) + args["eps"])}
    if symbol == "muls_add_kernel":
        return {"output_ptr": get("x_ptr").double() * args["scale"] + get("y_ptr").double()}
    if symbol == "swiglu_oai_kernel":
        x = get("hidden_states").double()
        limit = args["gemm1_clamp_limit"]
        gate = x[:, ::2].clamp(max=limit)
        up = x[:, 1::2].clamp(-limit, limit)
        return {"gated_output": (up + 1) * gate * torch.sigmoid(args["gemm1_alpha"] * gate)}
    raise ValueError(symbol)


def prepare(n):
    r = read(n + ".json")
    args = r["args"]
    assert not r.get("aliases")
    if r["symbol"] == "l1_norm_kernel" and not n.startswith("sg035safe_"):
        assert args["batch_size"] % 56 == 0
    info = report["cases"][n] = dict(symbol=r["symbol"], grid=r["grid"], compiled={}, failures={},
                                     arms=[], ref=r.get("ref"), start=time.time(), domain={}, restore=[])
    guard = 262144
    buffers = serving20_inputs(n, r, guard)
    slabs = {k: x.npu() for k, x in buffers.items()}
    tensors = {k: x.as_strided(args[k]["shape"], args[k]["stride"], guard) for k, x in slabs.items()}
    reference = serving20_reference(r, buffers, guard)
    assert set(reference) == set(r["writes"])
    jobs = compile_inputs(n, r, info, tensors)
    if not baseline_only:
        assert info["same_f1_bins"], "noop differs from JIT F1"
    info["compiled_at"] = time.time()
    values = [tensors.get(k, args[k]) for k in r["order"]]
    restored = {k: slabs[k][guard:-guard].clone() for k in cfg.get("restore", {}).get(n, [])}
    info["restore"] = list(restored)
    if r["symbol"] == "token_bin_counts_and_mask_kernel":
        assert set(restored) == {"bin_counts_ptr"}
    if r["symbol"] == "experts_compute_identity_kernel":
        assert set(restored) == {"expert_indices_ptr", "expert_scales_ptr"}

    if r["symbol"] == "_conv_state_rollback_kernel":
        assert set(restored) == {"conv_states_ptr"}
    if r["symbol"] in ("fused_sigmoid_gating_delta_rule_update_npu_kernel", "fused_sigmoid_gating_delta_rule_update_kernel"):
        assert set(restored) == {"h0_source"}

    def launch(label):
        for key, saved in restored.items():
            slabs[key][guard:-guard].copy_(saved)
        obj, grid = jobs[label]
        obj[grid](*values)

    def digest(tensor):
        return sha(memoryview(tensor.view(torch.uint8).numpy()))

    initial = info["input_hash"] = {k: digest(x) for k, x in buffers.items()}

    def check():
        torch.npu.synchronize()
        got = {}
        for key, slab in slabs.items():
            data = slab.cpu()
            assert torch.equal(data[:guard], buffers[key][:guard]), (key, "prefix guard changed")
            assert torch.equal(data[-guard:], buffers[key][-guard:]), (key, "suffix guard changed")
            value = digest(data)
            if value != initial[key]:
                if data.is_floating_point():
                    assert torch.isfinite(data).all(), key
                got[key] = value
        assert set(got) == set(reference)
        return got

    def reset():
        for key, slab in slabs.items():
            slab.copy_(buffers[key])

    baseline, outputs = {}, {}
    for label in jobs:
        if label != "f1":
            reset()
        launch(label)
        got = outputs[label] = check()
        if label == "f1":
            info["outputs"] = got
        details = info.setdefault("fp64", {})[label] = {}
        for key, expected in reference.items():
            actual = slabs[key].cpu()[guard:-guard].reshape_as(expected)
            if label == "f1":
                baseline[key] = actual
            prior = baseline[key]
            if r["symbol"] == "_split_qkv_and_compute_local_qk_var_kernel":
                assert torch.equal(actual, prior), (label, key, "differs from F1")
                if key == "qk_var_ptr":
                    torch.testing.assert_close(actual.double(), expected, atol=1e-8, rtol=1e-5)
                else:
                    assert torch.equal(actual, expected), (label, key, "unexpected QKV value")
            if r["symbol"].startswith("fused_sigmoid_gating_delta_rule_update"):
                assert torch.equal(actual, prior)
            if not actual.is_floating_point() or r["symbol"] in ("_clear_ssm_states_kernel", "experts_compute_identity_kernel", "_conv_state_rollback_kernel"):
                assert torch.equal(actual, expected) and torch.equal(actual, prior)
                continue
            if not torch.equal(actual, prior):
                delta = (actual.double() - prior.double()).abs()
                info.setdefault("deltas", {}).setdefault(label, {})[key] = dict(
                    max_abs=float(delta.max()), changed=int((actual != prior).sum()))
                if actual.dtype == torch.bfloat16:
                    steps = (actual.view(torch.int16).int() - prior.view(torch.int16).int()).abs()
                    assert int(steps.max()) <= 1, (key, "BF16 mismatch")
                else:
                    torch.testing.assert_close(actual, prior, atol=1e-5, rtol=1e-5)
            details[key] = dict(max_abs=float((actual.double() - expected).abs().max()))
            if actual.dtype in (torch.bfloat16, torch.float16):
                torch.testing.assert_close(actual, expected.to(actual.dtype))
            else:
                torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=1e-5)
        for _ in range(3):
            launch(label)
        assert check() == got, "repeated execution differs"
        info["arms"].append(label)
    reset()
    launch("f1")
    assert check() == outputs["f1"]
    for k, buf in buffers.items():
        buffers[k] = torch.cat((buf[:guard], buf[-guard:]))

    def post(label):
        assert check() == outputs[label]

    info["validated_at"] = time.time()
    print("READY", n, info["arms"], info["symbol"], flush=True)
    return launch, post
