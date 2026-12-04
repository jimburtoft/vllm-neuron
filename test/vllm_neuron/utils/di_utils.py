# SPDX-License-Identifier: Apache-2.0
"""Minimal DI utilities for logit tests."""

import time
from typing import Callable, List, Tuple

import torch
from openai import OpenAI


def detect_di_role(
    num_prefill_nodes: int = 1,
    num_decode_nodes: int = 1,
) -> Tuple[str, int, List[str], List[str]]:
    """Detect MPI role for xPyD topologies (works for single-node and multi-node).

    Single-node MPI: All ranks share the one pod address.
    Multi-node Kaizen: Discovers the address of each node from the pod hostname.

    The rank comes from the position of this node in the discovered address
    list, so the rank and the address list are the same fact. ``prefill_ips[0]``
    is therefore always the node that runs the prefill server, whatever order
    the MPI launcher mapped ranks onto pods. A rank that came from
    ``OMPI_COMM_WORLD_RANK`` instead can disagree with the address list, which
    makes each node wait on a peer address that serves a different role. See
    :func:`resolve_node_rank`.

    Args:
        num_prefill_nodes: Number of prefill nodes
        num_decode_nodes: Number of decode nodes

    Returns:
        (role, rank, prefill_ips, decode_ips)

    Raises:
        RuntimeError: If this node does not fill exactly one slot of a topology
            that spans several nodes.
    """
    from test.utils.network import (
        discover_node_ips,
        resolve_node_rank,
    )

    world_size = num_prefill_nodes + num_decode_nodes

    # Discover the address of each node, then read this node's rank out of that
    # same list. Both the role below and the prefill/decode slices then derive
    # from one ordering, so they cannot disagree.
    node_ips = discover_node_ips(world_size)
    rank = resolve_node_rank(node_ips)

    role = "prefill" if rank < num_prefill_nodes else "decode"
    prefill_ips = node_ips[:num_prefill_nodes]
    decode_ips = node_ips[num_prefill_nodes:]

    return role, rank, prefill_ips, decode_ips


def create_di_generate_fn(
    proxy_port: int,
    model_checkpoint: str,
    tokenizer,
    output_length: int,
) -> Callable:
    """Create generate function using logprobs API via proxy.

    Why new client? Need client pointing at proxy (port 8000),
    not prefill server (port 8100).
    """
    from transformers import AutoConfig

    # Create client for proxy (NOT the prefill server)
    client = OpenAI(
        api_key="EMPTY",
        base_url=f"http://localhost:{proxy_port}/v1",
        timeout=float(1800),  # Match server startup timeout (30 minutes)
    )

    vocab_size = AutoConfig.from_pretrained(model_checkpoint).get_text_config().vocab_size

    def generate_fn(input_ids: List[List[int]]):
        batch_logits = []
        batch_tokens = []

        for ids in input_ids:
            response = client.completions.create(
                model=model_checkpoint,
                prompt=ids,
                max_tokens=output_length,
                temperature=0.0,
                logprobs=vocab_size,
                extra_body={"return_token_ids": True},
            )

            # Extract logits from "token_id:N" format
            sequence_logits = []
            if (
                response.choices[0].logprobs
                and response.choices[0].logprobs.top_logprobs
            ):
                for top_logprobs_dict in response.choices[0].logprobs.top_logprobs:
                    token_ids, logprob_values = [], []
                    for token, logprob in top_logprobs_dict.items():
                        if token.startswith("token_id:"):
                            token_ids.append(int(token.split(":")[1]))
                            logprob_values.append(logprob)

                    max_id = max(token_ids) if token_ids else 0
                    token_tensor = torch.full(
                        (max(vocab_size, max_id + 1),), -float("inf")
                    )
                    token_tensor[torch.tensor(token_ids, dtype=torch.long)] = (
                        torch.tensor(logprob_values)
                    )
                    sequence_logits.append(token_tensor)

            batch_logits.append(torch.stack(sequence_logits, dim=0))

            # Extract actual sampled token IDs from response
            # Use token_ids if available, otherwise parse from tokens
            if (
                hasattr(response.choices[0], "token_ids")
                and response.choices[0].token_ids
            ):
                batch_tokens.append(
                    torch.tensor(response.choices[0].token_ids, dtype=torch.long)
                )
            else:
                # Fallback: extract token IDs from logprobs (greedy argmax)
                sampled_tokens = [
                    max(top_logprobs_dict.items(), key=lambda x: x[1])[0]
                    for top_logprobs_dict in response.choices[0].logprobs.top_logprobs
                ]
                sampled_token_ids = [
                    int(t.split(":")[1]) if t.startswith("token_id:") else 0
                    for t in sampled_tokens
                ]
                batch_tokens.append(torch.tensor(sampled_token_ids, dtype=torch.long))

        logits = torch.stack(batch_logits, dim=1)
        tokens = torch.stack(batch_tokens, dim=0)  # [batch_size, seq_len]
        return logits, tokens

    return generate_fn


def create_di_debug_logits_generate_fn(
    proxy_port: int,
    model_checkpoint: str,
    tokenizer,
    output_length: int,
    decode_server_port: int,
    dp_size: int = 1,
) -> Callable:
    """Create generate function that reads raw logits from debug logits files.

    In DI with speculative decoding, the OpenAI logprobs API is not supported
    because the spec decode path does not compute per-token logprobs. Instead,
    the decode server writes raw logits to shared memory via its debug_logits_dir
    and this function reads them directly.

    When dp_size=1, reads logits from DP rank 0.
    When dp_size > 1, reads from all DP ranks and merges by global batch_idx
    (encoded in the request ID by the server).
    """
    from transformers import AutoConfig
    from test.vllm_neuron.utils.server_utils import (
        _collect_debug_logits,
        _collect_debug_logits_multi_dp,
    )

    client = OpenAI(
        api_key="EMPTY",
        base_url=f"http://localhost:{proxy_port}/v1",
        timeout=float(1800),
    )

    model_vocab_size = AutoConfig.from_pretrained(model_checkpoint).get_text_config().vocab_size
    debug_logits_step_counters = [0] * dp_size

    def _send_batch_and_get_tokens(input_ids: List[List[int]]):
        """Send batch request and extract token IDs from response."""
        response = client.completions.create(
            model=model_checkpoint,
            prompt=input_ids,
            max_tokens=output_length,
            temperature=0.0,
            extra_body={"return_token_ids": True},
        )

        tokens = []
        for choice in sorted(response.choices, key=lambda c: c.index):
            if hasattr(choice, "token_ids") and choice.token_ids:
                tokens.append(choice.token_ids)
            else:
                tokens.append(tokenizer.encode(choice.text, add_special_tokens=False))
        return tokens

    def generate_fn(input_ids: List[List[int]]):
        prompt_len = len(input_ids[0])
        batch_size = len(input_ids)

        tokens = _send_batch_and_get_tokens(input_ids)
        actual_token_count = len(tokens[0])
        if actual_token_count == 0:
            raise RuntimeError(
                f"Server generated 0 tokens for prompt of length {prompt_len}"
            )

        if dp_size <= 1:
            logits, num_files_read = _collect_debug_logits(
                actual_token_count,
                start_step=debug_logits_step_counters[0],
                batch_size=batch_size,
                server_port=decode_server_port,
                dp_rank=0,
                timeout=60.0,
                min_position_id=prompt_len - 1,
            )
            debug_logits_step_counters[0] += num_files_read
        else:
            logits, num_files_per_rank = _collect_debug_logits_multi_dp(
                actual_token_count,
                start_steps=debug_logits_step_counters,
                batch_size=batch_size,
                server_port=decode_server_port,
                dp_size=dp_size,
                timeout=60.0,
                min_position_id=prompt_len - 1,
            )
            for rank in range(dp_size):
                debug_logits_step_counters[rank] += num_files_per_rank[rank]

        logits = logits[:, :, :model_vocab_size]
        tokens = torch.tensor(tokens, dtype=torch.long)
        tokens = tokens[:, :actual_token_count]

        return logits, tokens

    return generate_fn


def wait_for_proxy_healthy(proxy_port: int, timeout: int = 60) -> None:
    """Wait for proxy /health endpoint."""
    import requests

    health_url = f"http://localhost:{proxy_port}/health"
    for i in range(timeout):
        try:
            resp = requests.get(health_url, timeout=5)
            if resp.status_code == 200:
                print(f"Proxy ready after {i + 1}s")
                return
        except Exception:
            if (i + 1) % 10 == 0:
                print(f"  Waiting for proxy... {i + 1}/{timeout}s")
            time.sleep(1)

    raise RuntimeError(f"Proxy not healthy after {timeout}s")
