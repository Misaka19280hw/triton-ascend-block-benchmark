"""SGL numerical references and repeated seed checks."""

def semantic(torch, r, tensors, slabs, buffers, guard, launch, arms, reset):
    a = r['args']
    result = {}
    for trial in (0, 91, 283, 20260326):
        reset()
        gen = torch.Generator().manual_seed(trial)
        inputs = {}
        for k, v in tensors.items():
            if k in r['writes']:
                continue
            if trial != 0:
                vals = torch.empty(v.shape, dtype=v.dtype).uniform_(-1, 1, generator=gen)
                if trial == 20260326:
                    vals = torch.randn(v.shape, dtype=v.dtype, generator=gen)
                if trial == 283 and k == 'a':
                    vals.view(-1)[::3] = a['threshold'] / a['beta'] + 2
                v.copy_(vals)
            inputs[k] = v.cpu().double()
        if 'g' in r['writes']:
            x = inputs['a'] + inputs['dt_bias']
            ref = {'g': -torch.exp(inputs['A_log']) * torch.nn.functional.softplus(x, a['beta'], a['threshold'])}
        else:
            x = (inputs['hidden_state_ptr'] + inputs['residual_ptr']).half().double()
            ref = {'add_output_ptr': x, 'norm_output_ptr': x * torch.rsqrt(x.square().mean(-1, keepdim=True) + a['variance_epsilon']) * (1 + inputs['weight_ptr'])}
        errors = result[trial] = {}
        for arm in arms:
            for k in r['writes']:
                slabs[k].copy_(buffers[k])
            launch(arm)
            torch.npu.synchronize()
            output = {k: tensors[k].cpu() for k in r['writes']}
            if arm == 'f1':
                gold = output
            errors[arm] = {}
            for k, y in output.items():
                assert torch.equal(y.view(torch.uint8), gold[k].view(torch.uint8)), k
                tol = 0 if k == 'add_output_ptr' else 0.001 if k == 'norm_output_ptr' else 1e-05
                torch.testing.assert_close(y.double(), ref[k], rtol=tol, atol=tol)
                errors[arm][k] = float((y.double() - ref[k]).abs().max())
            for k, x in slabs.items():
                raw = x.cpu()
                assert torch.equal(raw[:guard], buffers[k][:guard]) and torch.equal(raw[-guard:], buffers[k][-guard:]), 'guard changed'
                if k in inputs:
                    assert torch.equal(tensors[k].cpu().double(), inputs[k])
    return result
