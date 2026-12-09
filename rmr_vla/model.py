"""Core JAX/Flax model wrapper for RMR-VLA two-pass inference (write pass + act pass)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .config import DEFAULT_ASSETS_DIR, InferenceConfig
from .prompts import format_act_prompt, history_window_indices
from .proprioception import LiberoMemNormalizer, StateNormalizer
from .weights import load_params, resolve_tokenizer


def _embed_table(state: Any) -> Any:
    leaf = state["PaliGemma"]["llm"]["embedder"]["input_embedding"]
    return leaf.value if hasattr(leaf, "value") else leaf


def _preprocess_rgb(images: np.ndarray, floating_resize: bool = False) -> Any:
    import jax.numpy as jnp

    if floating_resize:
        from openpi.shared import image_tools

        x = jnp.asarray(images, dtype=jnp.float32) / 255.0 * 2.0 - 1.0
        return image_tools.resize_with_pad(x, 224, 224)
    from openpi_client import image_tools

    resized = image_tools.resize_with_pad(np.asarray(images), 224, 224)
    return jnp.asarray(resized, dtype=jnp.float32) / 255.0 * 2.0 - 1.0


class RMRModel:
    """Single-copy GPU wrapper around the pi0.5 backbone supporting both write and act passes.

    Supports both RoboMME (`benchmark="robomme"`) and LIBERO-Mem (`benchmark="libero_mem"`)
    using vanilla upstream `mme_vla_suite` and `openpi` without requiring any source patches.
    """

    def __init__(
        self,
        checkpoint: str | Path,
        config: InferenceConfig | None = None,
        *,
        tokenizer_path: str | Path | None = None,
        assets_dir: str | Path = DEFAULT_ASSETS_DIR,
    ) -> None:
        import jax
        import jax.numpy as jnp
        import sentencepiece
        from flax import nnx
        from mme_vla_suite.models.integration.history_observation import HistAugObservation
        from mme_vla_suite.models.integration.history_pi0 import HistoryPi0Config, make_attn_mask
        from mme_vla_suite.shared.data_utils import pool_tokens_to_size
        from omegaconf import OmegaConf

        self.cfg = config or InferenceConfig()
        self.assets_dir = Path(assets_dir)

        tok_path = resolve_tokenizer(tokenizer_path)
        self.sp = sentencepiece.SentencePieceProcessor(model_file=str(tok_path))
        self.bos_id = int(self.sp.bos_id())
        self.eos_id = int(self.sp.eos_id())

        history_cfg = OmegaConf.create(
            {
                "integration_type": "context",
                "representation_type": "symbolic",
                "symbolic_memory": {"type": "grounded_subgoal"},
            }
        )
        model_cfg = HistoryPi0Config(
            pi05=True,
            action_horizon=self.cfg.action_horizon,
            use_history=True,
            history_config=history_cfg,
            discrete_state_input=False,
        )

        params = load_params(checkpoint, dtype=self.cfg.dtype)
        raw_model = model_cfg.load(params)
        del params
        graph, state = nnx.split(raw_model)
        del raw_model

        device = jax.devices()[0]
        self._graph = graph
        self._state = jax.device_put(state, device)
        self._obs_cls = HistAugObservation
        self._pool_fn = pool_tokens_to_size
        self._model_action_dim = int(model_cfg.action_dim)

        if self.cfg.benchmark == "robomme":
            from mme_vla_suite.policies.robomme_policy import RoboMMEInputs, RoboMMEOutputs
            from openpi import transforms
            from openpi.shared import normalize as openpi_normalize

            self.state_norm: StateNormalizer | LiberoMemNormalizer = StateNormalizer(
                self.assets_dir / "state_norm.json"
            )
            self.norm_stats = openpi_normalize.load(self.assets_dir)
            delta_mask = transforms.make_bool_mask(7, -1)
            self._act_input_transform = transforms.compose(
                [
                    RoboMMEInputs(model_type=model_cfg.model_type),
                    transforms.Normalize(self.norm_stats, use_quantiles=True),
                    transforms.ResizeImages(224, 224),
                    transforms.PadStatesAndActions(model_cfg.action_dim),
                ]
            )
            self._act_output_transform = transforms.compose(
                [
                    transforms.Unnormalize(self.norm_stats, use_quantiles=True),
                    transforms.AbsoluteActions(delta_mask),
                    RoboMMEOutputs(),
                ]
            )
        elif self.cfg.benchmark == "libero_mem":
            self.state_norm = LiberoMemNormalizer(self.assets_dir / "libero_mem_norm.json")
            self.norm_stats = None
            self._act_input_transform = None
            self._act_output_transform = None
        else:
            raise ValueError(f"Unsupported benchmark: {self.cfg.benchmark!r}")

        def _vision_encode(st: Any, images: Any) -> Any:
            return nnx.merge(graph, st).vision_encode(images)

        def _prefill(st: Any, batch: dict[str, Any]) -> tuple[Any, Any, Any, Any]:
            model = nnx.merge(graph, st)
            model.eval()
            parts = [
                batch["history"].astype(jnp.bfloat16),
                batch["anchor"].astype(jnp.bfloat16),
                batch["current"].astype(jnp.bfloat16),
            ]
            valid_parts = [
                batch["history_mask"],
                jnp.ones(batch["anchor"].shape[:2], dtype=bool),
                jnp.ones(batch["current"].shape[:2], dtype=bool),
            ]
            lang = model.PaliGemma.llm(batch["text"], method="embed").astype(jnp.bfloat16)
            tokens = jnp.concatenate([*parts, lang], axis=1)
            valid = jnp.concatenate([*valid_parts, batch["text_mask"]], axis=1)
            attn_mask = make_attn_mask(valid, jnp.zeros(valid.shape, dtype=bool))
            positions = jnp.cumsum(valid, axis=1) - 1
            outputs, kv_cache = model.PaliGemma.llm(
                [tokens, None],
                mask=attn_mask,
                positions=positions,
                adarms_cond=[None, None],
                mem_seq=[None, None],
                mem_mask=[None, None],
            )
            count = valid.sum(axis=1)
            last = jnp.argmax(jnp.cumsum(valid, axis=1) == count[:, None], axis=1)
            hidden = jnp.take_along_axis(outputs[0], last[:, None, None], axis=1)
            table = _embed_table(st)
            logits = jnp.dot(hidden.astype(jnp.float32), table.astype(jnp.float32).T)[:, 0]
            return jnp.argmax(logits, axis=-1).astype(jnp.int32), kv_cache, valid, count

        def _decode_step(
            st: Any,
            token: Any,
            kv_cache: Any,
            valid: Any,
            count: Any,
            step_idx: int,
        ) -> tuple[Any, Any]:
            model = nnx.merge(graph, st)
            model.eval()
            embedded = model.PaliGemma.llm(token[:, None], method="embed").astype(jnp.bfloat16)
            mask = jnp.concatenate([valid, jnp.ones((valid.shape[0], step_idx + 1), dtype=bool)], axis=1)[:, None, :]
            outputs, kv_cache = model.PaliGemma.llm(
                [embedded, None],
                mask=mask,
                positions=(count + step_idx)[:, None],
                adarms_cond=[None, None],
                mem_seq=[None, None],
                mem_mask=[None, None],
                kv_cache=kv_cache,
            )
            table = _embed_table(st)
            logits = jnp.dot(outputs[0].astype(jnp.float32), table.astype(jnp.float32).T)[:, 0]
            return jnp.argmax(logits, axis=-1).astype(jnp.int32), kv_cache

        num_steps = self.cfg.num_flow_steps

        def _sample_actions(st: Any, rng: Any, obs: Any) -> Any:
            return nnx.merge(graph, st).sample_actions(rng, obs, num_steps=num_steps)

        def _sample_libero(
            st: Any,
            visual: Any,
            lang: Any,
            lang_mask: Any,
            state_pad: Any,
            noise: Any,
        ) -> Any:
            model = nnx.merge(graph, st)
            model.eval()
            vis = visual.astype(jnp.bfloat16)
            lang_emb = model.PaliGemma.llm(lang, method="embed").astype(jnp.bfloat16)
            prefix = jnp.concatenate([vis, lang_emb], axis=1)
            pmask = jnp.concatenate([jnp.ones(vis.shape[:2], dtype=bool), lang_mask], axis=1)
            par = jnp.zeros(prefix.shape[1], dtype=bool).at[0].set(True)
            obs = HistAugObservation(images={}, image_masks={}, state=state_pad)
            _, kv_cache = model.PaliGemma.llm(
                [prefix, None],
                mask=make_attn_mask(pmask, par),
                positions=jnp.cumsum(pmask, axis=1) - 1,
            )

            def _flow_step(i: Any, z: Any) -> Any:
                tau = jnp.full((z.shape[0],), 1.0 - i / float(num_steps), dtype=jnp.float32)
                suffix, smask, sar, _, cond = model.embed_suffix(obs, z, tau)
                cross = jnp.broadcast_to(pmask[:, None, :], (z.shape[0], suffix.shape[1], pmask.shape[1]))
                mask = jnp.concatenate([cross, make_attn_mask(smask, sar)], axis=-1)
                positions = pmask.sum(axis=-1)[:, None] + jnp.cumsum(smask, axis=1) - 1
                (_, hidden), _ = model.PaliGemma.llm(
                    [None, suffix],
                    mask=mask,
                    positions=positions,
                    kv_cache=kv_cache,
                    adarms_cond=[None, cond],
                )
                velocity = model.action_out_proj(hidden[:, -model.action_horizon :])
                return z - (1.0 / float(num_steps)) * velocity

            return jax.lax.fori_loop(0, num_steps, _flow_step, noise)

        self._vision_fn = jax.jit(_vision_encode)
        self._prefill_fn = jax.jit(_prefill)
        self._step_fn = jax.jit(_decode_step, static_argnums=(5,))
        self._sample_fn = jax.jit(_sample_actions)
        self._sample_libero_fn = jax.jit(_sample_libero)

    def encode_history(self, images: np.ndarray) -> np.ndarray:
        """Encode (N, H, W, 3) uint8 front images into (N, 16, 2048) float16 pooled tokens."""
        import jax.numpy as jnp

        imgs = np.asarray(images, dtype=np.uint8)
        n_total = len(imgs)
        out = np.zeros((n_total, self.cfg.tokens_per_history_frame, self.cfg.visual_dim), dtype=np.float16)
        bs = 1 if (self.cfg.benchmark == "libero_mem" and n_total == 1) else self.cfg.encode_batch_size
        for lo in range(0, n_total, bs):
            chunk = imgs[lo : lo + bs]
            real = len(chunk)
            if real < bs:
                chunk = np.concatenate([chunk, np.repeat(chunk[-1:], bs - real, axis=0)], axis=0)
            x = _preprocess_rgb(chunk, floating_resize=True)
            feats = np.asarray(self._vision_fn(self._state, x[:, None]))[:, 0]
            pooled = np.asarray(
                self._pool_fn(
                    jnp.asarray(feats)[:, None],
                    target_size=self.cfg.tokens_per_history_frame,
                    pool_type="mean",
                ),
                dtype=np.float32,
            )[:, 0]
            out[lo : lo + real] = pooled[:real].astype(np.float16)
        return out

    def encode_current(self, image: np.ndarray) -> np.ndarray:
        """Encode one (H, W, 3) uint8 front image into (256, 2048) float16 full-resolution tokens."""
        if self.cfg.benchmark == "libero_mem":
            x = _preprocess_rgb(np.asarray(image, dtype=np.uint8)[None], floating_resize=False)
            feats = np.asarray(self._vision_fn(self._state, x[:, None])[0, 0], dtype=np.float32)
            return feats.astype(np.float16)
        bs = self.cfg.encode_batch_size
        batch = np.repeat(np.asarray(image, dtype=np.uint8)[None], bs, axis=0)
        x = _preprocess_rgb(batch, floating_resize=False)
        feats = np.asarray(self._vision_fn(self._state, x[:, None])[:1, 0], dtype=np.float32)[0]
        return feats.astype(np.float16)

    def write_prompt_fits(self, prompt_text: str) -> bool:
        return 1 + len(self.sp.encode(prompt_text)) <= self.cfg.write_prompt_max_tokens

    def act_prompt_fits(self, instruction: str, subgoal: str, state: np.ndarray) -> bool:
        state8 = np.asarray(state, dtype=np.float32)[:8]
        text = format_act_prompt(instruction, subgoal, self.state_norm.format_act_state(state8))
        return len(self.sp.encode(text, add_bos=True)) <= self.cfg.act_prompt_max_tokens

    def write_trace(
        self,
        history: np.ndarray,
        frame: int,
        current: np.ndarray,
        anchor: np.ndarray,
        prompt_text: str,
    ) -> str:
        """Run the autoregressive write pass (greedy decoding) and return the generated trace."""
        import jax

        ids = [self.bos_id, *self.sp.encode(prompt_text)]
        if len(ids) > self.cfg.write_prompt_max_tokens:
            raise ValueError(
                f"Write prompt has {len(ids)} tokens > limit {self.cfg.write_prompt_max_tokens}"
            )
        text = np.zeros(self.cfg.write_prompt_max_tokens, dtype=np.int32)
        text[: len(ids)] = ids
        text_mask = np.arange(self.cfg.write_prompt_max_tokens) < len(ids)

        win_ids = history_window_indices(frame, self.cfg.history_frames)
        budget = self.cfg.history_token_budget
        hist_tokens = np.zeros((budget, self.cfg.visual_dim), dtype=np.float16)
        n_hist = len(win_ids) * self.cfg.tokens_per_history_frame
        hist_tokens[:n_hist] = np.asarray(history[win_ids], dtype=np.float16).reshape(n_hist, self.cfg.visual_dim)
        hist_mask = np.arange(budget) < n_hist

        batch = {
            "history": hist_tokens[None],
            "history_mask": hist_mask[None],
            "anchor": np.asarray(anchor, dtype=np.float16)[None],
            "current": np.asarray(current, dtype=np.float16)[None],
            "text": text[None],
            "text_mask": text_mask[None],
        }

        token, kv_cache, valid, count = self._prefill_fn(self._state, batch)
        generated = [int(np.asarray(token)[0])]
        for step_idx in range(self.cfg.write_target_max_tokens - 1):
            if generated[-1] == self.eos_id:
                break
            token, kv_cache = self._step_fn(self._state, token, kv_cache, valid, count, step_idx)
            generated.append(int(np.asarray(token)[0]))
        jax.block_until_ready(token)

        if self.eos_id in generated:
            generated = generated[: generated.index(self.eos_id)]
        return self.sp.decode(generated)

    def sample_actions(
        self,
        front_image: np.ndarray,
        wrist_image: np.ndarray,
        state: np.ndarray,
        instruction: str,
        subgoal: str,
        rng: Any,
        *,
        noise: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run the flow-matching act pass and return an (action_horizon, action_dim) action chunk."""
        import jax
        import jax.numpy as jnp

        state8 = np.asarray(state, dtype=np.float32)[:8]
        act_text = format_act_prompt(instruction, subgoal, self.state_norm.format_act_state(state8))
        ids_list = list(self.sp.encode(act_text, add_bos=True))
        if len(ids_list) > self.cfg.act_prompt_max_tokens:
            raise ValueError(
                f"Act prompt has {len(ids_list)} tokens > limit {self.cfg.act_prompt_max_tokens}"
            )
        tok_ids = np.zeros(self.cfg.act_prompt_max_tokens, dtype=np.int32)
        tok_ids[: len(ids_list)] = ids_list
        tok_mask = np.arange(self.cfg.act_prompt_max_tokens) < len(ids_list)

        if self.cfg.benchmark == "libero_mem":
            assert isinstance(self.state_norm, LiberoMemNormalizer)
            views = np.stack([np.asarray(front_image, dtype=np.uint8), np.asarray(wrist_image, dtype=np.uint8)], axis=0)
            x = _preprocess_rgb(views, floating_resize=False)
            visual = np.asarray(self._vision_fn(self._state, x[None]), dtype=np.float32).reshape(1, -1, self.cfg.visual_dim)
            state_pad = np.zeros((1, self._model_action_dim), dtype=np.float32)
            state_pad[0, :8] = self.state_norm.normalize_state(state8)
            if noise is None:
                noise_arr = jax.random.normal(rng, (1, self.cfg.action_horizon, self._model_action_dim), dtype=jnp.float32)
            else:
                noise_arr = jnp.asarray(noise, dtype=jnp.float32)
            raw = np.asarray(
                self._sample_libero_fn(
                    self._state,
                    jnp.asarray(visual),
                    jnp.asarray(tok_ids[None]),
                    jnp.asarray(tok_mask[None]),
                    jnp.asarray(state_pad),
                    noise_arr,
                )
            )[0]
            actions = self.state_norm.postprocess_actions(raw)
        else:
            assert self._act_input_transform is not None and self._act_output_transform is not None
            transformed = self._act_input_transform(
                {
                    "observation/image": np.asarray(front_image),
                    "observation/wrist_image": np.asarray(wrist_image),
                    "observation/state": state8,
                    "prompt": instruction,
                    "simple_subgoal": subgoal,
                    "grounded_subgoal": subgoal,
                }
            )
            obs_dict = {
                "image": transformed["image"],
                "image_mask": transformed["image_mask"],
                "state": transformed["state"],
                "symbolic_tokenized_prompt": tok_ids,
                "symbolic_tokenized_prompt_mask": tok_mask,
            }
            batched = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], obs_dict)
            observation = self._obs_cls.from_dict(batched)

            raw_actions = self._sample_fn(self._state, rng, observation)
            outputs = {
                "state": np.asarray(observation.state[0]),
                "actions": np.asarray(raw_actions[0]),
            }
            result = self._act_output_transform(outputs)
            actions = np.asarray(result["actions"], dtype=np.float32)

        if actions.shape != (self.cfg.action_horizon, self.cfg.action_dim) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid sampled actions: shape={actions.shape}")
        return actions
