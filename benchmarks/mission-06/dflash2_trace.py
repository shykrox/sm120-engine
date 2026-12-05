"""Capture the first actual DFlash2 proposal in each offline scheduler rank."""

import hashlib
import json
import os
from pathlib import Path
import sys

from sglang.srt.entrypoints.engine import Engine


TRACE_ARM_ENV = "M06_DFLASH2_TRACE_ARM"


def run_scheduler_with_trace(server_args, port_args, gpu_id, tp_rank, pp_rank, dp_rank, pipe_writer,
                             *other, **kwargs):
    import torch
    from sglang.srt.managers.scheduler import run_scheduler_process
    from sglang.srt.speculative import dflash_worker_v2 as dflash

    original = dflash.DFlashWorkerV2._propose_selector_block
    lattice = dflash._selector_lattice
    captured = False
    armed = Path(os.environ[TRACE_ARM_ENV])

    def trace(worker, *, draft_logits_output, bs, lm_head, anchor_token_ids, sampling_info):
        nonlocal captured
        params = dict(draft_logits_output=draft_logits_output, bs=bs, lm_head=lm_head,
                      anchor_token_ids=anchor_token_ids, sampling_info=sampling_info)
        if captured or bs != 1 or not armed.is_file():
            return original(worker, **params)
        record = {'tp_rank': tp_rank, 'pp_rank': pp_rank, 'anchor_id': anchor_token_ids.item()}

        def inspect_lattice(draft_model, hidden, anchor_ids):
            candidates, scores = lattice(draft_model, hidden, anchor_ids)
            raw = hidden.detach().contiguous().cpu()
            record.update({'hidden_dtype': str(raw.dtype), 'hidden_shape': list(raw.shape),
                           'hidden_sha256': hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest(),
                           'candidate_ids': candidates[0].tolist()})
            return candidates, scores

        dflash._selector_lattice = inspect_lattice
        try:
            proposed = original(worker, **params)
        finally:
            dflash._selector_lattice = lattice
        record['proposal_ids'] = proposed[0].tolist()
        captured = True
        message = 'M06_DFLASH2_PROPOSAL=' + json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n'
        os.write(sys.stdout.fileno(), message.encode())
        return proposed

    dflash.DFlashWorkerV2._propose_selector_block = trace
    return run_scheduler_process(server_args, port_args, gpu_id, tp_rank, pp_rank, dp_rank, pipe_writer,
                                 *other, **kwargs)


class TraceEngine(Engine):
    run_scheduler_process_func = staticmethod(run_scheduler_with_trace)
