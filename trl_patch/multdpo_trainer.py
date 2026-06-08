# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import warnings
from typing import Any, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from transformers.cache_utils import DynamicCache
from accelerate import PartialState
from datasets import Dataset, IterableDataset

from .dpo_trainer import DPOTrainer
from .dpo_config import DPOConfig
from .utils import pad


class DataCollatorForMultDPO:
    """
    Data collator for Mult-DPO that handles variable-length lists of positives and negatives.

    Each example is expected to have:
        - prompt_input_ids: list[int]
        - positive_input_ids: list[list[int]]   (variable number of positives)
        - negative_input_ids: list[list[int]]   (variable number of negatives)
    
    Prompts are left-padded; responses are stored as Python lists (not padded into
    a single tensor) because each sample can have a different number of positives
    and negatives.  The trainer's compute_loss iterates over the batch and handles
    padding internally when building the KV-cache mini-batches.
    """

    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, examples: list[dict]) -> dict[str, Any]:
        # --- Prompts: pad into a [B, max_prompt_len] tensor (left-padded) ---
        prompt_input_ids = [torch.tensor(ex["prompt_input_ids"], dtype=torch.long) for ex in examples]
        prompt_attention_mask = [torch.ones_like(ids) for ids in prompt_input_ids]

        output = {
            "prompt_input_ids": pad(prompt_input_ids, padding_value=self.pad_token_id, padding_side="left"),
            "prompt_attention_mask": pad(prompt_attention_mask, padding_value=0, padding_side="left"),
        }

        # --- Positives / Negatives: keep as nested Python lists ---
        # Each element is a list of variable-length token id lists.
        # The trainer loops over the batch dimension and pads per-sample
        # when it builds the KV-cache mini-batches.
        output["positive_input_ids"] = [ex["positive_input_ids"] for ex in examples]
        output["positive_attention_mask"] = [ex.get("positive_attention_mask", [[1]*len(t) for t in ex["positive_input_ids"]]) for ex in examples]
        output["negative_input_ids"] = [ex["negative_input_ids"] for ex in examples]
        output["negative_attention_mask"] = [ex.get("negative_attention_mask", [[1]*len(t) for t in ex["negative_input_ids"]]) for ex in examples]

        return output


class MultDPOConfig(DPOConfig):
    """
    Configuration class for Mult-DPO training.
    
    Extends DPOConfig to support multiple positives and negatives.
    """
    
    def __init__(self, use_kv_cache: bool = True, response_batch_size: int = 20, **kwargs):
        """
        Args:
            use_kv_cache (`bool`, defaults to `True`):
                Whether to use KV-cache optimization for computing log probabilities
                over multiple positives and negatives.
            response_batch_size (`int`, defaults to `20`):
                Number of response continuations to process together in one forward
                pass when using KV-cache. For each data sample, positives and negatives
                are scored by expanding the cached prompt KV states and running the
                responses through the model in mini-batches of this size. Increase for
                throughput (more GPU memory), decrease to save memory.
        """
        super().__init__(**kwargs)
        self.use_kv_cache = use_kv_cache
        self.response_batch_size = response_batch_size


class MultDPOTrainer(DPOTrainer):
    """
    Trainer for Multinomial Direct Preference Optimization (Mult-DPO).
    
    This extends the standard DPO trainer to handle multiple positive and negative
    samples per prompt, using a tractable multinomial likelihood lower bound.
    
    Key differences from DPO:
    - Handles multiple positives and negatives per prompt
    - Uses KV-cache for efficient computation
    - Implements multinomial likelihood loss instead of pairwise loss
    
    Reference: "Mult-DPO: Multinomial Direct Preference Optimization for Recommender Systems"
    """
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_kv_cache = getattr(self.args, "use_kv_cache", True)
        self.response_batch_size = getattr(self.args, "response_batch_size", 20)
        if self.response_batch_size <= 0:
            raise ValueError("response_batch_size must be > 0.")
        # Override the DPOTrainer's DataCollatorForPreference (which expects
        # chosen_input_ids / rejected_input_ids) with our own collator that
        # handles positive_input_ids / negative_input_ids.
        self.data_collator = DataCollatorForMultDPO(pad_token_id=self.pad_token_id)

    def _set_signature_columns_if_needed(self):
        # Override DPOTrainer's version which hardcodes chosen_input_ids / rejected_input_ids.
        # Mult-DPO uses positive_input_ids / negative_input_ids instead.
        if self._signature_columns is None:
            self._signature_columns = [
                "prompt_input_ids",
                "prompt_attention_mask",
                "positive_input_ids",
                "positive_attention_mask",
                "negative_input_ids",
                "negative_attention_mask",
            ]
    
    def _prepare_dataset(
        self,
        dataset: Dataset | IterableDataset,
        processing_class: PreTrainedTokenizerBase,
        args: MultDPOConfig,
        dataset_name: str,
    ) -> Dataset | IterableDataset:
        """
        Prepare the dataset for Mult-DPO training.
        
        This overrides the base method to handle multiple positives and negatives.
        """
        # Build the kwargs for the `map` function
        map_kwargs = {}
        if isinstance(dataset, Dataset):  # IterableDataset does not support num_proc
            map_kwargs["num_proc"] = args.dataset_num_proc
            map_kwargs["writer_batch_size"] = 10
        
        with PartialState().main_process_first():
            # Tokenize the dataset
            if isinstance(dataset, Dataset):
                map_kwargs["desc"] = f"Tokenizing {dataset_name} dataset for Mult-DPO"
            
            dataset = dataset.map(
                self.tokenize_row,
                remove_columns=["positives", "negatives"],  # Remove original text columns
                fn_kwargs={
                    "processing_class": processing_class,
                    "add_special_tokens": False,
                },
                **map_kwargs,
            )
        
        return dataset
    
    @staticmethod
    def tokenize_row(
        feature: dict[str, list], processing_class: PreTrainedTokenizerBase, add_special_tokens: bool = True
    ) -> dict[str, list[int]]:
        """
        Tokenize a single row from a Mult-DPO dataset.
        
        Expected format:
        {
            "prompt": [...],  # conversation history
            "positives": [str1, str2, ...],  # list of positive responses
            "negatives": [str1, str2, ...]   # list of negative responses
        }
        
        Returns:
        {
            "prompt_input_ids": [...],
            "prompt_attention_mask": [...],
            "positive_input_ids": [[...], [...], ...],  # list of tokenized positives
            "positive_attention_mask": [[...], [...], ...],
            "negative_input_ids": [[...], [...], ...],  # list of tokenized negatives
            "negative_attention_mask": [[...], [...], ...],
        }
        """
        
        prompt = feature.get("prompt", [])
        positives = feature.get("positives", [])
        negatives = feature.get("negatives", [])
        
        if not positives or not negatives:
            raise ValueError(f"Each example must have at least one positive and one negative. Got {len(positives)} positives and {len(negatives)} negatives.")
        
        # Tokenize prompt
        prompt_tokens = processing_class.apply_chat_template(
            prompt, add_generation_prompt=True, tokenize=True, add_special_tokens=add_special_tokens
        )
        
        # Tokenize all positives
        positive_tokens_list = []
        for pos in positives:
            full_tokens = processing_class.apply_chat_template(
                prompt + [{"role": "assistant", "content": pos}],
                tokenize=True,
                add_special_tokens=add_special_tokens
            )
            # Extract only the completion tokens
            completion_tokens = full_tokens[len(prompt_tokens):]
            positive_tokens_list.append(completion_tokens)
        
        # Tokenize all negatives
        negative_tokens_list = []
        for neg in negatives:
            full_tokens = processing_class.apply_chat_template(
                prompt + [{"role": "assistant", "content": neg}],
                tokenize=True,
                add_special_tokens=add_special_tokens
            )
            # Extract only the completion tokens
            completion_tokens = full_tokens[len(prompt_tokens):]
            negative_tokens_list.append(completion_tokens)
        
        return {
            "prompt_input_ids": prompt_tokens,
            "prompt_attention_mask": [1] * len(prompt_tokens),
            "positive_input_ids": positive_tokens_list,
            "positive_attention_mask": [[1] * len(tokens) for tokens in positive_tokens_list],
            "negative_input_ids": negative_tokens_list,
            "negative_attention_mask": [[1] * len(tokens) for tokens in negative_tokens_list],
        }
    
    def _cache_num_layers(self, batched_kv):
        """Get number of layers in KV cache."""
        if hasattr(batched_kv, "to_legacy_cache"):
            return len(batched_kv.to_legacy_cache())
        if hasattr(batched_kv, "key_cache"):
            return len(batched_kv.key_cache)
        return len(batched_kv)
    
    def _cache_get_layer_kv(self, batched_kv, layer_idx):
        """Get key and value tensors for a specific layer."""
        if hasattr(batched_kv, "to_legacy_cache"):
            return batched_kv.to_legacy_cache()[layer_idx]
        if hasattr(batched_kv, "key_cache"):
            return batched_kv.key_cache[layer_idx], batched_kv.value_cache[layer_idx]
        return batched_kv[layer_idx]
    
    def _expand_cache(self, batched_kv, batch_idx, prefix_len, bsz):
        """
        Expand KV cache for a single prompt to multiple continuations.
        
        Args:
            batched_kv: The cached key-value states from prompt forward pass
            batch_idx: Index of the prompt in the batch
            prefix_len: Length of the prompt tokens
            bsz: Batch size to expand to (number of continuations)
        
        Returns:
            DynamicCache: Expanded cache ready for continuation generation
        """
        cache = DynamicCache()
        L = self._cache_num_layers(batched_kv)
        
        for l in range(L):
            k_all, v_all = self._cache_get_layer_kv(batched_kv, l)
            # Select the specific batch item and expand to bsz copies
            k = k_all[batch_idx:batch_idx+1, :, :prefix_len, :].expand(bsz, -1, -1, -1).contiguous()
            v = v_all[batch_idx:batch_idx+1, :, :prefix_len, :].expand(bsz, -1, -1, -1).contiguous()
            cache.update(k, v, l)
        
        return cache
    
    def compute_response_logps_with_kv_cache(
        self,
        model: nn.Module,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        response_input_ids_list: list[torch.Tensor],
        response_attention_mask_list: list[torch.Tensor],
        is_ref_model: bool = False,
    ) -> torch.Tensor:
        """
        Compute log probabilities for multiple responses using KV-cache optimization.
        
        Args:
            model: The language model
            prompt_input_ids: Tensor of shape [1, prompt_len]
            prompt_attention_mask: Tensor of shape [1, prompt_len]
            response_input_ids_list: List of response token tensors
            response_attention_mask_list: List of response attention masks
            is_ref_model: If True, run entirely under torch.no_grad().
                          If False (policy model), gradients flow through the
                          completion forward pass so the optimizer can update.
        
        Returns:
            torch.Tensor: Log probabilities for each response, shape [num_responses]
        """
        device = prompt_input_ids.device
        pad_token_id = self.pad_token_id
        
        # Step 1: Split prompt into prefix + last_token.
        #   prefix  → encoded via KV cache (no duplication)
        #   last_token → prepended to completions so logit[0] predicts response[0]
        # This matches the reference eval code: prefix_ids, last_token = conv_ids[:-1], conv_ids[-1]
        if prompt_input_ids.shape[1] < 2:
            raise ValueError(
                "Prompt must contain at least 2 tokens for KV-cache scoring "
                "(prefix + last_token split)."
            )
        prefix_ids = prompt_input_ids[:, :-1]           # [1, P-1]
        prefix_mask = prompt_attention_mask[:, :-1]      # [1, P-1]
        last_token = prompt_input_ids[0, -1].item()
        
        # Step 2: Forward pass on prefix to get KV cache.
        # Keep gradients for the policy model during training (more exact),
        # but avoid gradients for reference/eval paths.
        prefix_ctx = torch.no_grad() if (is_ref_model or not model.training) else torch.enable_grad()
        with prefix_ctx:
            prefix_outputs = model(
                input_ids=prefix_ids,
                attention_mask=prefix_mask,
                use_cache=True,
            )
            batched_kv = prefix_outputs.past_key_values
            prefix_len = prefix_ids.shape[1]              # P-1 (actual prefix, excluding last token)
        
        # Step 3: Process responses in mini-batches
        num_responses = len(response_input_ids_list)
        all_logps: list[torch.Tensor] = []
        
        for start_idx in range(0, num_responses, self.response_batch_size):
            end_idx = min(start_idx + self.response_batch_size, num_responses)
            curr_batch_size = end_idx - start_idx
            
            # Get current batch of responses
            batch_responses = response_input_ids_list[start_idx:end_idx]
            batch_masks = response_attention_mask_list[start_idx:end_idx]
            
            # Find max length in this batch
            max_len = max(r.shape[0] for r in batch_responses)
            
            # Pad responses to same length
            padded_responses = torch.full(
                (curr_batch_size, max_len),
                pad_token_id,
                dtype=torch.long,
                device=device
            )
            
            response_lens = []
            for i, (resp, mask) in enumerate(zip(batch_responses, batch_masks)):
                resp_len = resp.shape[0]
                padded_responses[i, :resp_len] = resp
                response_lens.append(resp_len)
            
            # Prepend last token of prompt to each response
            input_ids = torch.cat([
                torch.full((curr_batch_size, 1), last_token, dtype=torch.long, device=device),
                padded_responses
            ], dim=1)
            
            # Create attention mask
            attn_mask = torch.zeros(
                (curr_batch_size, prefix_len + 1 + max_len),
                device=device
            )
            attn_mask[:, :prefix_len] = 1  # Attend to all prompt tokens
            for i, resp_len in enumerate(response_lens):
                attn_mask[i, prefix_len:prefix_len + 1 + resp_len] = 1
            
            # Expand KV cache for this batch
            expanded_cache = self._expand_cache(batched_kv, 0, prefix_len, curr_batch_size)
            
            # Forward pass with cached prompt.
            # For the policy model we need gradients; for ref model we don't.
            maybe_no_grad = torch.no_grad() if (is_ref_model or not model.training) else torch.enable_grad()
            with maybe_no_grad:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    past_key_values=expanded_cache,
                    use_cache=False,
                )
            
            # Compute log probabilities efficiently — only for target tokens.
            # logits shape: [curr_batch_size, 1 + max_len, vocab_size]
            # We only need log probs at positions 0..resp_len-1 for each response.
            logits = outputs.logits[:, :max_len, :]  # [curr_batch_size, max_len, V]
            
            # Gather logits for target tokens first (much smaller tensor for backward)
            # padded_responses: [curr_batch_size, max_len]
            target_logits = logits.gather(-1, padded_responses.unsqueeze(-1)).squeeze(-1)  # [curr_batch_size, max_len]
            # log_softmax normalization: log p(target) = target_logit - logsumexp(all logits)
            log_normalizer = logits.logsumexp(dim=-1)  # [curr_batch_size, max_len]
            token_logps = target_logits - log_normalizer  # [curr_batch_size, max_len]
            
            # Mask out padding and sum per response (preserves grad graph)
            for i, resp_len in enumerate(response_lens):
                all_logps.append(token_logps[i, :resp_len].sum())
        
        return torch.stack(all_logps)
    
    def compute_all_logps(
        self,
        model: nn.Module,
        batch: dict[str, torch.Tensor],
        is_ref_model: bool = False,
    ) -> dict[str, torch.Tensor]:
        """
        Compute log probabilities for all positives and negatives in the batch.
        
        Args:
            model: The model to use (policy or reference)
            batch: Batch containing prompt_input_ids and lists of positive/negative responses
            is_ref_model: Whether this is the reference model
        
        Returns:
            dict with keys:
                - positive_logps: List of tensors, one per batch item
                - negative_logps: List of tensors, one per batch item
        """
        batch_size = batch["prompt_input_ids"].shape[0]
        device = batch["prompt_input_ids"].device
        
        # Set model to eval mode for reference model
        original_mode = model.training
        if is_ref_model:
            model.eval()
        
        all_positive_logps = []
        all_negative_logps = []
        
        try:
            for i in range(batch_size):
                # Strip left-padding so the KV cache only contains real
                # token entries and completions don't attend to padding.
                mask_i = batch["prompt_attention_mask"][i]
                pad_count = int((mask_i == 0).sum().item())
                prompt_ids = batch["prompt_input_ids"][i:i+1, pad_count:]       # [1, actual_len]
                prompt_mask = batch["prompt_attention_mask"][i:i+1, pad_count:]  # [1, actual_len]
                
                # Get positive and negative responses for this sample
                pos_ids_list = batch["positive_input_ids"][i]
                pos_mask_list = batch["positive_attention_mask"][i]
                neg_ids_list = batch["negative_input_ids"][i]
                neg_mask_list = batch["negative_attention_mask"][i]
                
                # Convert to tensors and move to device
                pos_ids_list = [torch.tensor(t, dtype=torch.long, device=device) if not isinstance(t, torch.Tensor) else t.to(device) for t in pos_ids_list]
                pos_mask_list = [torch.tensor(t, dtype=torch.long, device=device) if not isinstance(t, torch.Tensor) else t.to(device) for t in pos_mask_list]
                neg_ids_list = [torch.tensor(t, dtype=torch.long, device=device) if not isinstance(t, torch.Tensor) else t.to(device) for t in neg_ids_list]
                neg_mask_list = [torch.tensor(t, dtype=torch.long, device=device) if not isinstance(t, torch.Tensor) else t.to(device) for t in neg_mask_list]
                
                # Combine positives + negatives so the prefix KV is computed
                # only ONCE per sample (not twice).
                num_pos = len(pos_ids_list)
                combined_ids = pos_ids_list + neg_ids_list
                combined_masks = pos_mask_list + neg_mask_list
                
                if self.use_kv_cache:
                    combined_logps = self.compute_response_logps_with_kv_cache(
                        model, prompt_ids, prompt_mask, combined_ids, combined_masks,
                        is_ref_model=is_ref_model,
                    )
                else:
                    combined_logps = self._compute_logps_without_cache(
                        model, prompt_ids, prompt_mask, combined_ids, combined_masks,
                        is_ref_model=is_ref_model,
                    )
                
                all_positive_logps.append(combined_logps[:num_pos])
                all_negative_logps.append(combined_logps[num_pos:])
        finally:
            # Restore original training mode
            if original_mode:
                model.train()
            else:
                model.eval()
        
        return {
            "positive_logps": all_positive_logps,  # List of tensors
            "negative_logps": all_negative_logps,  # List of tensors
        }
    
    def _compute_logps_without_cache(
        self,
        model: nn.Module,
        prompt_input_ids: torch.Tensor,
        prompt_attention_mask: torch.Tensor,
        response_input_ids_list: list[torch.Tensor],
        response_attention_mask_list: list[torch.Tensor],
        is_ref_model: bool = False,
    ) -> torch.Tensor:
        """Compute log probabilities without KV cache (fallback method)."""
        device = prompt_input_ids.device
        all_logps: list[torch.Tensor] = []
        
        maybe_no_grad = torch.no_grad() if (is_ref_model or not model.training) else torch.enable_grad()
        
        for i, (resp_ids, resp_mask) in enumerate(zip(response_input_ids_list, response_attention_mask_list)):
            # Concatenate prompt and response
            full_ids = torch.cat([prompt_input_ids, resp_ids.unsqueeze(0)], dim=1)
            full_mask = torch.cat([prompt_attention_mask, resp_mask.unsqueeze(0)], dim=1)
            
            with maybe_no_grad:
                outputs = model(input_ids=full_ids, attention_mask=full_mask)
                logits = outputs.logits
            
            # Compute log probs only for response tokens
            prompt_len = prompt_input_ids.shape[1]
            resp_len = resp_ids.shape[0]
            
            # Shift: logits[t] predicts token[t+1]
            response_logits = logits[0, prompt_len-1:prompt_len-1+resp_len]  # [resp_len, V]
            
            # Efficient: gather target logit then subtract logsumexp
            target_logits = response_logits.gather(-1, resp_ids.unsqueeze(-1)).squeeze(-1)  # [resp_len]
            log_normalizer = response_logits.logsumexp(dim=-1)  # [resp_len]
            token_logps = target_logits - log_normalizer  # [resp_len]
            all_logps.append(token_logps.sum())
        
        return torch.stack(all_logps)
    
    def multdpo_loss(
        self,
        policy_positive_logps: torch.Tensor,
        policy_negative_logps: torch.Tensor,
        ref_positive_logps: torch.Tensor,
        ref_negative_logps: torch.Tensor,
        beta: float,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """
        Compute the Mult-DPO loss based on multinomial likelihood.
        
        The MN likelihood is:
            p_MN(E) = k! * ∏_{e ∈ positives} (w(e) / W)
        
        where:
            w(e) = exp(β * log(π_θ(e|x) / π_ref(e|x)))
            W = Σ_{e ∈ all_items} w(e)
        
        Taking negative log:
            L_MN = -log(k!) - Σ_{e ∈ positives} β * log(π_θ/π_ref) + k * log(W)
        
        Since -log(k!) is constant w.r.t. the model parameters θ, it does not
        affect the gradient and is dropped from the computed loss.  The loss we
        actually minimize is:
            L = - Σ_{e ∈ positives} β * log(π_θ/π_ref) + k * log(W)
        
        Args:
            policy_positive_logps: Log P(pos | prompt) under policy, shape [num_positives]
            policy_negative_logps: Log P(neg | prompt) under policy, shape [num_negatives]
            ref_positive_logps: Log P(pos | prompt) under reference, shape [num_positives]
            ref_negative_logps: Log P(neg | prompt) under reference, shape [num_negatives]
            beta: Temperature parameter
        
        Returns:
            loss: Scalar loss
            metrics: Dictionary with auxiliary metrics
        """
        device = policy_positive_logps.device
        
        # Compute log-ratios: log(π_θ / π_ref)
        positive_logratios = policy_positive_logps - ref_positive_logps
        negative_logratios = policy_negative_logps - ref_negative_logps
        
        # Compute weights: w(e) = exp(β * log-ratio)
        # In log space for numerical stability
        positive_log_weights = beta * positive_logratios
        negative_log_weights = beta * negative_logratios
        
        # Compute log(W) = log(Σ w(e)) using logsumexp
        all_log_weights = torch.cat([positive_log_weights, negative_log_weights])
        log_W = torch.logsumexp(all_log_weights, dim=0)
        
        # Number of positives
        k = len(positive_logratios)
        
        # Mult-DPO loss (up to a constant):
        #   Full:  L = -log(k!) - Σ log(w(pos)) + k * log(W)
        #   Since -log(k!) is constant w.r.t. θ it contributes zero gradient,
        #   so we drop it.  The optimized loss is:
        #     L = - Σ β*log-ratio(pos) + k * log(W)
        loss = -positive_log_weights.sum() + k * log_W
        
        # Compute rewards for logging
        positive_rewards = beta * positive_logratios.detach()
        negative_rewards = beta * negative_logratios.detach()
        
        metrics = {
            "positive_rewards_mean": positive_rewards.mean(),
            "positive_rewards_max": positive_rewards.max(),
            "positive_rewards_min": positive_rewards.min(),
            "negative_rewards_mean": negative_rewards.mean(),
            "negative_rewards_max": negative_rewards.max(),
            "negative_rewards_min": negative_rewards.min(),
            "reward_margin": positive_rewards.mean() - negative_rewards.mean(),
            "log_W": log_W.detach(),
            "num_positives": torch.tensor(k, device=device),
            "num_negatives": torch.tensor(len(negative_logratios), device=device),
        }
        
        return loss, metrics
    
    def get_batch_loss_metrics(
        self,
        model: PreTrainedModel | nn.Module,
        batch: dict[str, Any],
        train_eval: Literal["train", "eval"] = "train",
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """
        Compute the Mult-DPO loss for a batch.
        
        This overrides the standard DPO loss computation.
        """
        metrics = {}
        
        # Compute log probs under policy model
        policy_output = self.compute_all_logps(model, batch, is_ref_model=False)
        
        # Compute log probs under reference model
        if not self.reference_free:
            if self.ref_model is not None:
                ref_output = self.compute_all_logps(self.ref_model, batch, is_ref_model=True)
            else:
                # Use policy model with no-grad context
                with self.null_ref_context():
                    ref_output = self.compute_all_logps(model, batch, is_ref_model=True)
        else:
            # Reference-free: use zeros for reference log probs
            device = batch["prompt_input_ids"].device
            ref_output = {
                "positive_logps": [torch.zeros_like(p) for p in policy_output["positive_logps"]],
                "negative_logps": [torch.zeros_like(n) for n in policy_output["negative_logps"]],
            }
        
        # Compute loss for each example in batch
        batch_size = len(policy_output["positive_logps"])
        losses = []
        
        for i in range(batch_size):
            loss, sample_metrics = self.multdpo_loss(
                policy_positive_logps=policy_output["positive_logps"][i],
                policy_negative_logps=policy_output["negative_logps"][i],
                ref_positive_logps=ref_output["positive_logps"][i],
                ref_negative_logps=ref_output["negative_logps"][i],
                beta=self.beta,
            )
            losses.append(loss)
            
            # Accumulate metrics
            for key, value in sample_metrics.items():
                if key not in metrics:
                    metrics[key] = []
                metrics[key].append(value.item() if torch.is_tensor(value) else value)
        
        # Average losses and metrics
        total_loss = torch.stack(losses).mean()
        
        prefix = "eval_" if train_eval == "eval" else ""
        averaged_metrics = {}
        for key, values in metrics.items():
            averaged_metrics[f"{prefix}{key}"] = sum(values) / len(values)
        
        return total_loss, averaged_metrics
    
    def compute_loss(
        self,
        model: PreTrainedModel | nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        return_outputs=False,
        num_items_in_batch=None,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[str, float]]:
        """Override compute_loss to use Mult-DPO loss."""
        loss, metrics = self.get_batch_loss_metrics(model, inputs, train_eval="train")
        
        # Move loss to correct device
        loss = loss.to(self.args.device)
        
        # Log metrics
        self.store_metrics(metrics, train_eval="train")
        
        if return_outputs:
            return loss, metrics
        
        return loss

    def prediction_step(
        self,
        model: PreTrainedModel | nn.Module,
        inputs: dict[str, torch.Tensor | Any],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        # DPOTrainer's prediction_step expects chosen/rejected logits keys that
        # Mult-DPO does not produce. Keep eval robust by returning loss only.
        with torch.no_grad():
            loss, metrics = self.get_batch_loss_metrics(model, inputs, train_eval="eval")
        self.store_metrics(metrics, train_eval="eval")
        if prediction_loss_only:
            return loss.detach(), None, None
        return loss.detach(), None, None